"""The language model as a feature extractor, not a trader (decision of 24 November 2026).

The judge reads one day's headline digest, and nothing else: no prices, no date, no position.
It returns four scores on a fixed scale. Those scores become inputs to a small statistical model
(oilnews.forecast) fit walk-forward; the model, not the language model, makes the forecast.

The judge is GPT-5.1, whose training data ends in September 2024, before the window. Its answers
are cached by a hash of everything that could change them, so a rerun replays exactly. Several
seeds are asked and averaged, since one answer of GPT-5.1 is a noisy draw (notebook 06)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCORES = ("supply", "demand", "surprise", "net")
SCALE = (-2, 2)

JUDGE_SYSTEM = """You are a crude oil market analyst. You will be shown one day's oil-related news headlines, each with the first sentence of its article. You do not know the date, the price, or what happened next. Read the headlines and score the day on four fixed scales. Answer with JSON only.

supply: the news for physical crude supply over the coming weeks. -2 = clearly looser (more barrels: output rises, disruptions end, sanctions ease), 0 = nothing material or balanced, +2 = clearly tighter (outages, attacks on infrastructure, embargoes, OPEC+ cuts).
demand: the news for crude demand over the coming weeks. -2 = clearly weaker (recession signs, weak Chinese data, demand forecasts cut), 0 = nothing material or balanced, +2 = clearly stronger.
surprise: how unexpected the day's news is for someone who has followed the oil market. 0 = routine, nothing a reader would not already expect; 2 = a genuine shock or a clear change of course.
net: your own one-number view of what the day's news implies for the crude price over the next few sessions, -2 = clearly bearish, 0 = no view, +2 = clearly bullish. Use 0 freely: most days carry no usable signal.

Integers only. Do not infer the date or the price level from the headlines; score the news as news."""

JUDGE_SCHEMA = {"type": "object", "additionalProperties": False,
                "properties": {"supply": {"type": "integer", "minimum": -2, "maximum": 2},
                               "demand": {"type": "integer", "minimum": -2, "maximum": 2},
                               "surprise": {"type": "integer", "minimum": 0, "maximum": 2},
                               "net": {"type": "integer", "minimum": -2, "maximum": 2},
                               "note": {"type": "string", "description": "one sentence: the headline that drove the net score"}},
                "required": ["supply", "demand", "surprise", "net", "note"]}


class Judge:
    """score(digest) -> dict of the four scores and the note, cached on disk."""

    def __init__(self, backend, model: str, seed: int = 7, temperature: float = 0.0, max_tokens: int = 300,
                 cache_dir: Path | str = "data/llm_cache", name: str = "judge"):
        self.backend, self.model, self.seed, self.temperature, self.max_tokens = backend, model, seed, temperature, max_tokens
        self.cache_dir = Path(cache_dir) / f"{name}_s{seed}"
        self.calls = 0; self.cached = 0; self.prompt_tokens = 0; self.completion_tokens = 0

    def _key(self, user: str) -> str:
        sig = getattr(self.backend, "signature", {})
        blob = json.dumps([getattr(self.backend, "name", "?"), sig, self.model, self.temperature, self.seed,
                           self.max_tokens, JUDGE_SYSTEM, user], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:24]

    def score(self, digest: str) -> dict:
        user = _strip_header(digest)
        path = self.cache_dir / f"{self._key(user)}.json"
        if path.exists():
            d = json.loads(path.read_text()); self.cached += 1
        else:
            t0 = time.time()
            r = self.backend.complete(JUDGE_SYSTEM, user, self.model, self.temperature, JUDGE_SCHEMA, self.seed, self.max_tokens)
            d = {"text": r.text, "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                 "latency_s": round(time.time() - t0, 2)}
            self.cache_dir.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(d))
            self.calls += 1
        self.prompt_tokens += d.get("prompt_tokens") or 0; self.completion_tokens += d.get("completion_tokens") or 0
        return parse_scores(d["text"])


def _strip_header(digest: str) -> str:
    """The judge sees the headlines, not the counts line (which names 'today' and the set-aside count)."""
    lines = digest.split("\n")
    body = [ln for ln in lines if ln.startswith("- ")]
    if not body:
        return "No oil-related headlines today."
    return "\n".join(body)


def parse_scores(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`"); t = t[t.find("{"):]
    try:
        d = json.loads(t[t.find("{"): t.rfind("}") + 1])
    except Exception:
        return {k: np.nan for k in SCORES} | {"note": "unparsable", "valid": False}
    out = {}
    for k in SCORES:
        v = d.get(k)
        lo, hi = (0, 2) if k == "surprise" else SCALE
        out[k] = float(np.clip(v, lo, hi)) if isinstance(v, (int, float)) else np.nan
    out["note"] = str(d.get("note", ""))[:300]; out["valid"] = all(not np.isnan(out[k]) for k in SCORES)
    return out


def score_digests(backend, model: str, digests: dict[str, str], cache_dir, seeds=(7, 8, 9), on_day=None) -> pd.DataFrame:
    """Every digest, every seed. Returns one row per (decision_date, seed)."""
    rows = []
    judges = {s: Judge(backend, model, seed=s, cache_dir=cache_dir) for s in seeds}
    for i, (d, text) in enumerate(sorted(digests.items())):
        for s, j in judges.items():
            rows.append({"decision_date": d, "seed": s, **j.score(text)})
        if on_day:
            on_day(i + 1, len(digests), judges)
    return pd.DataFrame(rows)


def average_scores(scored: pd.DataFrame) -> pd.DataFrame:
    """Mean of each score across seeds, per day, plus the seed-to-seed spread of `net`."""
    g = scored.groupby("decision_date")
    out = g[list(SCORES)].mean()
    out["net_spread"] = g["net"].agg(lambda x: x.max() - x.min())
    out["n_seeds"] = g["seed"].nunique()
    return out
