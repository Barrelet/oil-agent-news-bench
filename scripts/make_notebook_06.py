"""Generates notebooks/06_seeds.ipynb: does the ranked news beat no news when the model is rerun?

    python scripts/make_notebook_06.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))        # noqa: E731

md("""# 06 — Two more seeds: is the gain from the news repeatable?

In notebook 05 the v3 news arm made +40.9% and the no-news arm +21.8%, on one run each. GPT-5.1 at a fixed seed is not deterministic, and the trilogy showed that the same prompt rerun can move a year's result by ten points. One pair of runs cannot separate the news from the dice.

**The test, fixed before the run (24 November 2026):** rerun the two arms with seeds 8 and 9. Everything else is identical to notebook 05: the same 208 days, Prompt 2, `reasoning_effort="low"`, the v3 digests for the news arm, nothing for the other.

**The rule:** the news counts as a repeatable gain if, on the day-by-day test (the days the two arms want different positions, the next day's return times the difference in position), the news arm beats the no-news arm **in all three seed pairs** (7, 8, 9). Alongside: the pooled count over the three pairs, the spread between seeds of the same arm as the yardstick for noise, and the forecast skill of every run.

Four new runs, about $5.""")

code("""import sys, os, json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from oilnews import rules
from oilnews.data import Market, load_or_download
from oilnews.agents import Flat, BuyAndHold, NewsLLMAgent
from oilnews.backends import OpenAICompatibleBackend, load_env_file
from oilnews.replay import run, decision_dates, season_span, collect_saved
from oilnews.metrics import random_traders_cached, forecast_scores, pnl_metrics, trade_metrics
from oilnews.live import LiveView
from oilnews.report import export_summary, load_summary, pnl_chart, LABELS, COLOR
from oilnews import news

START, END = "2025-12-01", "2026-09-30"
SEEDS = [7, 8, 9]
RUN_SEEDS = False                  # set True to start the four new runs
PRICE_IN, PRICE_OUT = 1.25, 10.00
CACHE = ROOT / "data" / "llm_cache"
RESULTS = ROOT / "data" / "results"
SUMMARY = ROOT / "data" / "summary"
NEWS = ROOT / "data" / "news"
SIDE = {"long": 1, "short": -1, "flat": 0}

load_env_file(ROOT)
md_ = Market.from_raw(load_or_download(ROOT / "data" / "wti_daily.csv"), adjust_rolls=rules.ADJUST_ROLLS)
span = season_span(md_, START, END)
dds = decision_dates(md_, START, END)
digests3 = news.load_digests(NEWS, version=3)
assert set(digests3) >= {str(t.date()) for t in dds}, "run notebook 05 first"
print(f"{span['days']} decisions; v3 digests loaded")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def name(arm, seed):
    base = "gpt-5-1_P2_none" if arm == "none" else "gpt-5-1_P2v3_real"
    return base if seed == 7 else f"{base}_s{seed}"


def cost(records):
    p = sum(r.prompt_tokens or 0 for r in records); c = sum(r.completion_tokens or 0 for r in records)
    return p * PRICE_IN / 1e6 + c * PRICE_OUT / 1e6


def play(agent):
    print(f"==== {agent.name}: {LABELS.get(agent.name, agent.name)} ====")
    view = LiveView()
    res = run(md_, [agent], START, END, on_day=view.day, on_decision=view.decision, log_dir=RESULTS / agent.name)[agent.name]
    log, tr = res["log"], res["trades"]
    print(f"done: {len(agent.records)} answers ({sum(x.cached for x in agent.records)} saved earlier), "
          f"{sum(bool(x.invalid) for x in agent.records)} invalid, cost ${cost(agent.records):.2f}")
    print(f"days long / short / flat: {(log['held'] == 'long').sum()} / {(log['held'] == 'short').sum()} / {(log['held'] == 'flat').sum()}; "
          f"trades {len(tr)}; final P&L {res['balance'].iloc[-1] - 10_000:+,.0f}")
    return res""")

md("""## 1. The four runs

Seed 7 of both arms already exists (notebooks 02 and 05). Each cell is one run and can be rerun on its own.""")
code("""assert os.environ.get("OPENAI_API_KEY"), "No OPENAI_API_KEY in local_settings.py"
gpt = OpenAICompatibleBackend("https://api.openai.com/v1", "OPENAI_API_KEY", reasoning_effort="low")
assert "gpt-5.1" in gpt.list_models()

def player(arm, seed):
    return NewsLLMAgent(name(arm, seed), gpt, "gpt-5.1", prompt="P2", arm=arm, digests=digests3 if arm == "real" else None,
                        note=news.NEWS_NOTE_V3, cache_dir=CACHE, seed=seed)

have = collect_saved(RESULTS)
print("already saved:", [name(a, s) for a in ("none", "real") for s in SEEDS if name(a, s) in have])""")
code("""if not RUN_SEEDS: raise SystemExit("RUN_SEEDS is False: set it to True in the first cell to start the runs.")
play(player("none", 8))""")
code("""if not RUN_SEEDS: raise SystemExit("RUN_SEEDS is False")
play(player("real", 8))""")
code("""if not RUN_SEEDS: raise SystemExit("RUN_SEEDS is False")
play(player("none", 9))""")
code("""if not RUN_SEEDS: raise SystemExit("RUN_SEEDS is False")
play(player("real", 9))""")

md("""## 2. The six runs side by side""")
code("""base = run(md_, [Flat(), BuyAndHold()], START, END)
null = random_traders_cached(md_, RESULTS, START, END)
saved = collect_saved(RESULTS)
export_summary({**saved, **base}, null, SUMMARY, {**span, "window_start": START, "window_end": END,
                                                 "versions": ["v1", "v2", "v3", "v3 seeds 8 and 9"], "run_date": str(pd.Timestamp.today().date())})
S = load_summary(ROOT, "summary")
runs = {(a, s): saved[name(a, s)] for a in ("none", "real") for s in SEEDS if name(a, s) in saved}
rows = []
for (a, s), r in runs.items():
    pm, tm, fs = pnl_metrics(r["balance"]), trade_metrics(r["trades"], r["log"]), forecast_scores(r["log"])
    rows.append({"arm": "ranked news" if a == "real" else "no news", "seed": s, "return": f"{pm['total_return']:+.1%}",
                 "beats random (in 100)": round(S.value(LABELS[name(a, s)], "beats_random")), "trades": tm["n_trades"],
                 "days long": (r["log"]["held"] == "long").sum(), "days short": (r["log"]["held"] == "short").sum(),
                 "days in cash": tm["days_flat"], "worst drop": f"{pm['max_drawdown']:.0%}",
                 "Brier skill": round(fs["brier_skill"], 3), "direction right": f"{fs['hit_rate']:.0%}"})
tab = pd.DataFrame(rows).set_index(["arm", "seed"]).sort_index()
display(tab)
for a in ("no news", "ranked news"):
    if a in tab.index.get_level_values(0):
        rets = tab.loc[a, "return"].str.rstrip("%").astype(float)
        print(f"{a}: returns across seeds {rets.min():+.1f}% to {rets.max():+.1f}%, spread {rets.max() - rets.min():.1f} points")""")
code("""pnl_chart(S, [LABELS[name(a, s)] for (a, s) in runs] + ["Hold oil all year"], "GPT-5.1, no news and ranked news, three seeds each: cumulative P&L, USD"); plt.show()""")

md("""## 3. The day-by-day test, pair by pair, and the rule""")
code("""def edge(a, b):
    \"\"\"Run a against run b on the days they want different positions: next-day return x (position a - position b).\"\"\"
    A, B = a["log"].set_index("decision_date"), b["log"].set_index("decision_date")
    ret = B["next_close"] / B["close"] - 1
    pa, pb = A["wanted"].map(SIDE), B["wanted"].map(SIDE)
    return ((pa - pb) * ret)[pa != pb]

def row(label, e):
    return {"pair": label, "days differing": len(e), "better": int((e > 0).sum()), "worse": int((e < 0).sum()),
            "net per $10k": round(e.sum() * 1e4), "t": round(e.mean() / e.std() * np.sqrt(len(e)), 2) if len(e) > 1 else np.nan}

rows, pooled = [], []
for s in SEEDS:
    if ("real", s) in runs and ("none", s) in runs:
        e = edge(runs[("real", s)], runs[("none", s)]); pooled.append(e)
        rows.append(row(f"news seed {s} vs no news seed {s}", e))
if pooled:
    allp = pd.concat(pooled); rows.append(row("the three pairs pooled", allp))
# the yardstick: the same arm against itself with another seed
for a, lab in (("none", "no news"), ("real", "news")):
    for s1, s2 in ((7, 8), (7, 9), (8, 9)):
        if (a, s1) in runs and (a, s2) in runs:
            rows.append(row(f"{lab} seed {s1} vs {lab} seed {s2}", edge(runs[(a, s1)], runs[(a, s2)])))
cmp = pd.DataFrame(rows).set_index("pair")
display(cmp)
wins = [r["net per $10k"] > 0 for r in rows if r["pair"].startswith("news seed")]
if len(wins) == 3:
    print(f"\\nPre-registered rule: news beats no news in all three seed pairs: {all(wins)}  ({sum(wins)} of 3)")
else:
    print(f"\\n{len(wins)} of 3 pairs available so far")""")
code("""# every news run against every no-news run (nine pairs): the sign, without the seed pairing
grid = pd.DataFrame({f"no news s{sn}": {f"news s{sr}": round(edge(runs[("real", sr)], runs[("none", sn)]).sum() * 1e4)
                                        for sr in SEEDS if ("real", sr) in runs} for sn in SEEDS if ("none", sn) in runs})
print("net per $10k on the days the two runs differ, news run (rows) against no-news run (columns):")
display(grid)
if grid.size: print(f"positive in {(grid > 0).sum().sum()} of {grid.size} pairs; median {grid.stack().median():+.0f}")""")

md("""## 4. Does the news still take the shorts away?""")
code("""rows = []
for (a, s), r in sorted(runs.items()):
    log = r["log"]
    rows.append({"arm": "ranked news" if a == "real" else "no news", "seed": s,
                 "days short": int((log["wanted"] == "short").sum()), "days long": int((log["wanted"] == "long").sum()),
                 "days flat": int((log["wanted"] == "flat").sum()), "mean p_up": round(log["p_up"].mean(), 3)})
pd.DataFrame(rows).set_index(["arm", "seed"])""")

md("""## 5. What the seeds found

*[To write after the run.]*""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "06_seeds.ipynb"
nbf.write(nb, out)
print("wrote", out)
