"""The players: baselines, random traders and language models.

Every agent implements `decide(payload) -> Decision`. Agents that need the long
price history set `needs_history = True` and receive payload["_closes"],
the closes up to and including the decision date, never later.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .prompt import MANDATES, render_text
from .schema import Decision, json_schema, parse_llm


class Agent:
    name = "agent"
    needs_history = False
    exempt_from_stop = False     # only the hold-oil benchmark has no disaster stop

    def reset(self) -> None:
        pass

    def decide(self, payload: dict) -> Decision:  # pragma: no cover
        raise NotImplementedError


def _current(payload: dict) -> str:
    return payload["position"]["position"]


# ---- baselines ----------------------------------------------------------------------------
class Flat(Agent):
    """Never trades. The 'do nothing' line: exactly $10,000 at the end."""
    name = "flat"

    def decide(self, payload):
        return Decision("flat", p_up=0.5)


class BuyAndHold(Agent):
    """Long from the first open to the last close, no stop: what holding oil made.
    The one player without the disaster stop (a benchmark, not a trader)."""
    name = "buy_and_hold"
    exempt_from_stop = True

    def decide(self, payload):
        return Decision("long", p_up=0.5)


class RandomTrader(Agent):
    """September's coin-flipper, on one market. When flat: 50% chance a day to open,
    long or short with equal odds. When in a trade: 10% chance a day to close it. Its
    trades carry the game's disaster stop like everyone else's. Its p_up is a random
    number. Seeded, so the 1,000 runs are reproducible."""

    def __init__(self, seed: int = 0, p_open: float = 0.5, p_close: float = 0.1):
        self.seed, self.p_open, self.p_close = seed, p_open, p_close
        self.name = f"random_s{seed}"
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def decide(self, payload):
        cur, c = _current(payload), payload["_close"]
        p_up = float(self.rng.uniform())
        if cur == "flat":
            if self.rng.random() < self.p_open:
                side = "long" if self.rng.random() < 0.5 else "short"
                return Decision(side, p_up=p_up)
            return Decision("flat", p_up=p_up)
        if self.rng.random() < self.p_close:
            return Decision("flat", p_up=p_up)
        return Decision(cur, p_up=p_up)


# ---- language models ------------------------------------------------------------------------
@dataclass
class CallRecord:
    date: str
    latency_s: float
    cached: bool
    prompt_tokens: int | None
    completion_tokens: int | None
    repaired: bool
    invalid: str


class LLMAgent(Agent):
    """A language model playing the game. `backend` has September's interface:
    complete(system, user, model, temperature, schema, seed, max_tokens) -> object with
    .text, .prompt_tokens, .completion_tokens, .latency_s. September's OllamaBackend and
    OpenAICompatibleBackend plug in unchanged. Every answer is cached on disk by a hash
    of everything that could change it, so a rerun replays the season exactly."""

    def __init__(self, name: str, backend, model: str, prompt: str = "P3", temperature: float = 0.0,
                 seed: int | None = 7, max_tokens: int = 700, cache_dir: Path | str = "data/llm_cache", sizes: bool = False):
        from .prompt import MANDATE_P2_SIZED
        self.name, self.backend, self.model, self.prompt = name, backend, model, prompt
        self.temperature, self.seed, self.max_tokens, self.sizes = temperature, seed, max_tokens, sizes
        if sizes and prompt != "P2":
            raise ValueError("half positions (v2) are defined for Prompt 2 only")
        self.system = MANDATE_P2_SIZED if sizes else MANDATES[prompt]
        self.schema = json_schema(sizes=sizes)
        self.cache_dir = Path(cache_dir) / name
        self.records: list[CallRecord] = []

    def _key(self, user: str) -> str:
        sig = getattr(self.backend, "signature", {})
        blob = json.dumps([getattr(self.backend, "name", "?"), sig, self.model, self.temperature, self.seed,
                           self.max_tokens, self.system, user], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:24]

    def _complete(self, user: str) -> tuple[str, dict]:
        key = self._key(user)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            d = json.loads(path.read_text())
            return d["text"], {**d["meta"], "cached": True}
        t0 = time.time()
        r = self.backend.complete(self.system, user, self.model, self.temperature, self.schema, self.seed, self.max_tokens)
        meta = {"latency_s": round(time.time() - t0, 2), "prompt_tokens": getattr(r, "prompt_tokens", None),
                "completion_tokens": getattr(r, "completion_tokens", None), "cached": False}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": self.model, "system": self.system, "user": user, "text": r.text, "meta": meta}))
        return r.text, meta

    def extra_text(self, payload: dict) -> str:
        """Anything appended to the day's data (the news arms override this)."""
        return ""

    def _parse(self, text: str, payload: dict):
        return parse_llm(_strip_fences(text))

    def decide(self, payload):
        """Backend failures (Ollama down, network) are NOT caught here: they stop the run,
        and running again resumes from the saved answers. Only an answer the model actually
        gave that cannot be used becomes a hold, after one repair attempt."""
        user = render_text(payload, self.sizes) + self.extra_text(payload)
        text, meta = self._complete(user)
        ans, err = self._parse(text, payload)
        repaired = False
        if ans is None:   # one repair attempt, as in September
            repaired = True
            text, meta2 = self._complete(user + f"\n\nYour previous answer was invalid: {err[:300]}\nReturn corrected JSON only.")
            meta = {**meta2, "latency_s": meta["latency_s"] + meta2["latency_s"]}
            ans, err = self._parse(text, payload)
        if ans is None:
            d = Decision.hold(_current(payload), f"invalid answer: {err[:200]}")
        else:
            d = Decision(ans.position, p_up=ans.p_up, thesis=ans.thesis, reasoning=ans.reasoning)
        self.records.append(CallRecord(payload["_date"], meta["latency_s"], meta["cached"], meta.get("prompt_tokens"),
                                       meta.get("completion_tokens"), repaired, d.invalid))
        return d


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    return t.strip()


class NewsLLMAgent(LLMAgent):
    """The same language-model player, with the day's headline digest appended to the data.
    arm = "none" (identical to the trilogy's player), "real" (the day's own digest) or
    "shuffled" (another day's digest, by a fixed mapping). The system prompt of the two news
    arms carries one extra paragraph (news.NEWS_NOTE) explaining the block."""

    def __init__(self, name: str, backend, model: str, prompt: str, arm: str, digests: dict[str, str] | None = None,
                 mapping: dict[str, str] | None = None, note: str | None = None, **kw):
        from .news import NEWS_NOTE
        super().__init__(name, backend, model, prompt=prompt, **kw)
        if note is None:
            note = NEWS_NOTE
        if arm not in ("none", "real", "shuffled"):
            raise ValueError(f"unknown arm {arm!r}")
        if arm != "none" and not digests:
            raise ValueError("the news arms need the digests")
        if arm == "shuffled" and not mapping:
            raise ValueError("the shuffled arm needs the day mapping")
        self.arm, self.digests, self.mapping = arm, digests or {}, mapping or {}
        if arm != "none":
            self.system = self.system + note

    def extra_text(self, payload: dict) -> str:
        if self.arm == "none":
            return ""
        day = payload["_date"]
        src = self.mapping[day] if self.arm == "shuffled" else day
        if src not in self.digests:
            raise KeyError(f"no digest for {src}")
        return "\n\n" + self.digests[src]
