"""Generates notebooks/02_runs.ipynb: the three arms for each player, one cell per run.

    python scripts/make_notebook_02.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))        # noqa: E731

md("""# 02 — The runs: no news, real news, shuffled news

Two players, three arms each, the same 208 days (1 December 2025 to 30 September 2026), the same rules as the trilogy.

| Player | Prompt | Why this prompt |
|---|---|---|
| GPT-5.1 (OpenAI API, `reasoning_effort="low"`, seed 7) | P2, plus risk rules | its best in the trilogy: +35.2% on the full year |
| Qwen3 8B (Ollama, thinking off, temperature 0, seed 7) | P3, the structured brief | its best in the trilogy: +11.4% |

The three arms: **none** (the trilogy's player, word for word), **real** (the day's own headlines appended to the data), **shuffled** (another day's headlines, by the fixed mapping from notebook 01). The two news arms carry one extra paragraph in their prompt, printed in notebook 01.

**Costs and stops.** Every answer is saved the moment it arrives, so any cell can be interrupted and rerun. GPT-5.1 costs money: section 3 plays ten days first and projects the bill, and the full runs start only when you set `RUN_GPT = True`. Qwen runs on this machine: each arm is roughly one evening, and the full runs start only when `RUN_QWEN = True`.

Each run is one cell, so a prompt can be rerun on its own. Results go to `data/results/<player>_<arm>/`; notebook 03 reads them back.""")

code("""import sys, os, json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from oilnews import rules
from oilnews.data import Market, load_or_download
from oilnews.engine import Book
from oilnews.prompt import build_payload, render_text
from oilnews.agents import Flat, BuyAndHold, NewsLLMAgent
from oilnews.backends import OpenAICompatibleBackend, OllamaBackend, load_env_file
from oilnews.replay import run, decision_dates, season_span, end_after, collect_saved
from oilnews.metrics import random_traders_cached
from oilnews.live import LiveView
from oilnews.report import export_summary, load_summary, scoreboard, LABELS
from oilnews import news

START, END = "2025-12-01", "2026-09-30"
ARMS = ["none", "real", "shuffled"]
RUN_GPT = False                    # set True after reading the projection in section 3
RUN_QWEN = False                   # set True to start the Qwen arms (about one evening each)
PRICE_IN, PRICE_OUT = 1.25, 10.00  # GPT-5.1 list prices, USD per million tokens (check before running)
CACHE = ROOT / "data" / "llm_cache"
RESULTS = ROOT / "data" / "results"
SUMMARY = ROOT / "data" / "summary"

load_env_file(ROOT)
md_ = Market.from_raw(load_or_download(ROOT / "data" / "wti_daily.csv"), adjust_rolls=rules.ADJUST_ROLLS)
span = season_span(md_, START, END)
dds = decision_dates(md_, START, END)
digests = news.load_digests(ROOT / "data" / "news")
mapping = json.load(open(ROOT / "data" / "news" / "news_shuffle.json"))
assert set(digests) >= {str(t.date()) for t in dds} and set(mapping) >= {str(t.date()) for t in dds}, "run notebook 01 first"
print(f"{span['days']} decisions; first trade at the open of {span['first_fill']}, last mark at the close of {span['last_mark']}; "
      f"{len(digests)} digests loaded")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def cost(records):
    p = sum(r.prompt_tokens or 0 for r in records); c = sum(r.completion_tokens or 0 for r in records)
    return p * PRICE_IN / 1e6 + c * PRICE_OUT / 1e6, p, c


def player(model_key, backend, model, prompt, arm):
    return NewsLLMAgent(f"{model_key}_{prompt}_{arm}", backend, model, prompt=prompt, arm=arm,
                        digests=digests, mapping=mapping, cache_dir=CACHE)


def play(agent, end=END, save=True, show=True):
    \"\"\"Play one agent from START to `end`; save the run unless it is a look.\"\"\"
    print(f"==== {agent.name}: {LABELS.get(agent.name, agent.name)} ====")
    view = LiveView()
    res = run(md_, [agent], START, end, on_day=view.day if show else None, on_decision=view.decision if show else None,
              log_dir=(RESULTS / agent.name) if save else None)[agent.name]
    live = [x.latency_s for x in agent.records if not x.cached]
    log, tr = res["log"], res["trades"]
    print(f"done: {len(agent.records)} answers ({sum(x.cached for x in agent.records)} saved earlier), "
          f"{sum(x.repaired for x in agent.records)} repaired, {sum(bool(x.invalid) for x in agent.records)} invalid, "
          f"{np.mean(live) if live else 0:.1f}s per live answer")
    print(f"days long / short / flat: {(log['held'] == 'long').sum()} / {(log['held'] == 'short').sum()} / {(log['held'] == 'flat').sum()}; "
          f"trades {len(tr)}; distinct p_up values {log['p_up'].round(2).nunique()}; final P&L {res['balance'].iloc[-1] - 10_000:+,.0f}")
    return res""")

md("""## 1. Backends""")
code("""assert os.environ.get("OPENAI_API_KEY"), "No OPENAI_API_KEY in local_settings.py"
gpt = OpenAICompatibleBackend("https://api.openai.com/v1", "OPENAI_API_KEY", reasoning_effort="low")
assert "gpt-5.1" in gpt.list_models(), "gpt-5.1 is not offered to this key"
print("✓ OpenAI answers, key found (not shown)")
ollama = OllamaBackend(think=False)
try:
    models = ollama.list_models(); print("✓ Ollama is running; qwen3:8b", "available" if any(m.startswith("qwen3:8b") for m in models) else "NOT pulled")
except Exception as e:
    print(f"Ollama is not reachable ({e}); start it before section 5")""")

md("""## 2. One day by hand: GPT-5.1 with and without the headlines

The same day, the same data, the same prompt but for the headline block. First day of the window.""")
code("""t = dds[0]
payload = build_payload(md_.asof(t), Book().snapshot(float(md_.bar(t)["close"])))
for arm in ["none", "real"]:
    a = player("gpt-5-1", gpt, "gpt-5.1", "P2", arm)
    d = a.decide(payload); r = a.records[-1]
    usd, p_tok, c_tok = cost([r])
    print(f"--- {arm}: {p_tok} prompt tokens, {c_tok} answer tokens, ${usd:.4f}")
    print(f"POSITION {d.position}   P_UP {d.p_up}   THESIS {d.thesis}")
    print(f"REASONING {d.reasoning}\\n")
print(digests[str(t.date())])""")

md("""## 3. Ten days with real news, and the projected bill

Ten days of the `real` arm through the game (these answers are saved and reused by the full run), then the projection for three arms.""")
code("""look = player("gpt-5-1", gpt, "gpt-5.1", "P2", "real")
play(look, end=end_after(md_, 10, START), save=False)
usd, p_tok, c_tok = cost(look.records)
n = len(look.records)
print(f"\\n{n} answers: {p_tok:,} prompt tokens, {c_tok:,} answer tokens, ${usd:.3f}")
print(f"PROJECTION, three arms x {span['days']} days = {3 * span['days']} answers: ≈ ${usd / n * 3 * span['days']:.0f} "
      f"(the none arm is cheaper: no headline block, and some days may already be cached)")""")

md("""## 4. GPT-5.1, the three arms

Set `RUN_GPT = True` in the first cell, then run the three cells. One line per day, as in the trilogy.""")
code("""if not RUN_GPT: raise SystemExit("RUN_GPT is False: read the projection, then set it to True in the first cell.")
gpt_runs = {}
gpt_runs["none"] = play(player("gpt-5-1", gpt, "gpt-5.1", "P2", "none"))""")
code("""if not RUN_GPT: raise SystemExit("RUN_GPT is False")
gpt_runs["real"] = play(player("gpt-5-1", gpt, "gpt-5.1", "P2", "real"))""")
code("""if not RUN_GPT: raise SystemExit("RUN_GPT is False")
gpt_runs["shuffled"] = play(player("gpt-5-1", gpt, "gpt-5.1", "P2", "shuffled"))""")

md("""## 5. Qwen3 8B, the three arms

Set `RUN_QWEN = True`, start Ollama, and run one cell per evening if you prefer. Each arm is about 208 answers at 10 to 20 seconds each; the news arms are slower because the prompt is longer.""")
code("""if not RUN_QWEN: raise SystemExit("RUN_QWEN is False: set it to True in the first cell to start the Qwen arms.")
qwen_runs = {}
qwen_runs["none"] = play(player("qwen3-8b", ollama, "qwen3:8b", "P3", "none"))""")
code("""if not RUN_QWEN: raise SystemExit("RUN_QWEN is False")
qwen_runs["real"] = play(player("qwen3-8b", ollama, "qwen3:8b", "P3", "real"))""")
code("""if not RUN_QWEN: raise SystemExit("RUN_QWEN is False")
qwen_runs["shuffled"] = play(player("qwen3-8b", ollama, "qwen3:8b", "P3", "shuffled"))""")

md("""## 6. Baselines, the 1,000 random traders for this window, and the summary

Reads back every run saved so far, adds do-nothing, hold-oil and the random traders played on exactly these 208 days, and writes `data/summary/` for notebook 03. Safe to run with some arms still missing: it reports what is there.""")
code("""base = run(md_, [Flat(), BuyAndHold()], START, END)
null = random_traders_cached(md_, RESULTS, START, END, on_batch=lambda done, n, s: print(f"\\r  random traders {done}/{n}  {s:.0f}s", end=""))
print("\\nrandom traders for the window", null["window"].iloc[0])
saved = collect_saved(RESULTS)
assert all(len(r["log"]) == span["days"] for r in saved.values()), "a saved run does not cover the window (rerun it)"
export_summary({**saved, **base}, null, SUMMARY, {**span, "window_start": START, "window_end": END, "arms": ARMS,
                                                 "run_date": str(pd.Timestamp.today().date())})
S = load_summary(ROOT, "summary")
print("players saved so far:", ", ".join(LABELS.get(k, k) for k in saved) or "none yet")
scoreboard(S, [LABELS.get(k, k) for k in saved] + ["Do nothing (cash)", "Hold oil all year"])""")

md("""Next: `03_results.ipynb`, what changed with the news.""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "02_runs.ipynb"
nbf.write(nb, out)
print("wrote", out)
