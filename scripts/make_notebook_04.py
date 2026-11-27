"""Generates notebooks/04_v2_runs.ipynb: the pre-registered v2 player, GPT-5.1 only, three arms once.

    python scripts/make_notebook_04.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))        # noqa: E731

md("""# 04 — v2: four changes, pre-registered, run once

Notebooks 02 and 03 showed that the real headlines changed what GPT-5.1 did (it held back and kept its gains) without making its forecasts better. The v1 player could only be all in or in cash, saw one day of headlines at a time, and read them at the lowest reasoning setting. **v2 changes four things at once, written down here before the run (22 November 2026):**

1. **Half positions.** Five choices instead of three: long, half long, flat, half short, short. Moving between a full and a half position on the same side is one fill on the amount changed; the entry price and the disaster stop stay. One sentence added to Prompt 2; nothing else in the brief changes.
2. **A memory of the news.** Under today's headlines, the top three headlines of each of the previous five trading days, dated. Still point in time: every one of them was published before its own day's close.
3. **A bigger, better-ordered digest.** Up to 12 headlines and about 900 tokens instead of 10 and 450, ordered by a fixed list of source quality (wire-like and specialist outlets first) rather than by the size of the site.
4. **More thinking.** `reasoning_effort="medium"` instead of `low`, about three times the cost per answer.

**Same everything else:** the same 208 days, the same rules, Prompt 2, the same three arms (none, real, shuffled), the same shuffle mapping. GPT-5.1 only; Qwen stays at v1.

**The success rule, fixed before the run:** v2 counts as better if its real-news arm beats v1's real-news arm (+49.8%) and beats its own shuffled arm. Forecast skill is reported either way. One run per arm, so the comparison is one path against one; the write-up says so.

**What this cannot do:** separate the four changes, or settle noise against signal. It is tested on the same year it was designed after, with no second year of news available; pre-registering it and reporting it once, whatever comes out, is the most that can be done.""")

code("""import sys, os, json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from oilnews import rules
from oilnews.data import Market, load_or_download
from oilnews.engine import Book
from oilnews.prompt import build_payload, render_text, MANDATE_P2_SIZED, MANDATE_P2
from oilnews.agents import Flat, BuyAndHold, NewsLLMAgent
from oilnews.backends import OpenAICompatibleBackend, load_env_file
from oilnews.replay import run, decision_dates, season_span, end_after, collect_saved
from oilnews.metrics import random_traders_cached, forecast_scores, pnl_metrics, trade_metrics
from oilnews.live import LiveView
from oilnews.report import export_summary, load_summary, scoreboard, pnl_chart, luck_chart, LABELS, COLOR
from oilnews import news

START, END = "2025-12-01", "2026-09-30"
ARMS = ["none", "real", "shuffled"]
RUN_V2 = False                     # set True after reading the projection in section 3
PRICE_IN, PRICE_OUT = 1.25, 10.00  # GPT-5.1 list prices, USD per million tokens
CACHE = ROOT / "data" / "llm_cache"
RESULTS = ROOT / "data" / "results"
SUMMARY = ROOT / "data" / "summary"

load_env_file(ROOT)
ARTICLES = os.environ.get("ARTICLES_PATH")
md_ = Market.from_raw(load_or_download(ROOT / "data" / "wti_daily.csv"), adjust_rolls=rules.ADJUST_ROLLS)
span = season_span(md_, START, END)
dds = decision_dates(md_, START, END)
mapping = json.load(open(ROOT / "data" / "news" / "news_shuffle.json"))
print(f"{span['days']} decisions; first trade at the open of {span['first_fill']}, last mark at the close of {span['last_mark']}")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def cost(records):
    p = sum(r.prompt_tokens or 0 for r in records); c = sum(r.completion_tokens or 0 for r in records)
    return p * PRICE_IN / 1e6 + c * PRICE_OUT / 1e6, p, c


def play(agent, end=END, save=True):
    print(f"==== {agent.name}: {LABELS.get(agent.name, agent.name)} ====")
    view = LiveView()
    res = run(md_, [agent], START, end, on_day=view.day, on_decision=view.decision, log_dir=(RESULTS / agent.name) if save else None)[agent.name]
    live = [x.latency_s for x in agent.records if not x.cached]
    log, tr = res["log"], res["trades"]
    print(f"done: {len(agent.records)} answers ({sum(x.cached for x in agent.records)} saved earlier), "
          f"{sum(x.repaired for x in agent.records)} repaired, {sum(bool(x.invalid) for x in agent.records)} invalid, "
          f"{np.mean(live) if live else 0:.1f}s per live answer, cost so far ${cost(agent.records)[0]:.2f}")
    print(f"days long / short / flat: {log['held'].isin(['long', 'half_long']).sum()} / {log['held'].isin(['short', 'half_short']).sum()} / {(log['held'] == 'flat').sum()} "
          f"(half-size days: {log['held'].isin(['half_long', 'half_short']).sum()}); trades {len(tr)}; final P&L {res['balance'].iloc[-1] - 10_000:+,.0f}")
    return res""")

md("""## 1. The v2 digest: bigger, by source quality, with a five-day memory""")
code("""assert ARTICLES and Path(ARTICLES).exists(), "ARTICLES_PATH in local_settings.py"
articles = news.load_articles(ARTICLES)
digests2, counts2 = news.build_digests(articles, md_, START, END, version=2)
news.save_digests(digests2, counts2, ROOT / "data" / "news", version=2)
print("v2 digests written (local); counts published as news_daily_counts_v2.csv")
print(counts2[["n_articles", "n_shown", "digest_tokens"]].describe().round(1).loc[["mean", "50%", "min", "max"]])
print("\\n" + digests2["2026-03-06"])""")

md("""## 2. What changed in the brief

The only words that differ between v1's and v2's system prompt:""")
code("""import difflib
for line in difflib.unified_diff(MANDATE_P2.split(". "), MANDATE_P2_SIZED.split(". "), lineterm="", n=0):
    if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
        print(line)""")

md("""## 3. One day by hand, and ten days with the projected bill

`reasoning_effort="medium"`: the same model thinking longer. The ten-day look plays the real-news arm through the game; those answers are saved and reused by the full run.""")
code("""assert os.environ.get("OPENAI_API_KEY"), "No OPENAI_API_KEY in local_settings.py"
gpt_med = OpenAICompatibleBackend("https://api.openai.com/v1", "OPENAI_API_KEY", reasoning_effort="medium")
assert "gpt-5.1" in gpt_med.list_models()

def player(arm):
    return NewsLLMAgent(f"gpt-5-1_P2v2_{arm}", gpt_med, "gpt-5.1", prompt="P2", arm=arm, digests=digests2, mapping=mapping,
                        cache_dir=CACHE, sizes=True)

t = dds[0]
payload = build_payload(md_.asof(t), Book().snapshot(float(md_.bar(t)["close"])))
a = player("real"); d = a.decide(payload); r = a.records[-1]
usd, p_tok, c_tok = cost([r])
print(f"{t.date()}: {p_tok} prompt tokens, {c_tok} answer tokens (reasoning included), ${usd:.4f}, {r.latency_s:.1f}s")
print(f"POSITION {d.position}   P_UP {d.p_up}   THESIS {d.thesis}\\nREASONING {d.reasoning}")""")
code("""look = player("real")
play(look, end=end_after(md_, 10, START), save=False)
usd, p_tok, c_tok = cost(look.records); n = len(look.records)
print(f"\\n{n} answers: {p_tok:,} prompt tokens, {c_tok:,} answer tokens, ${usd:.3f}")
print(f"PROJECTION, three arms x {span['days']} days: ≈ ${usd / n * 3 * span['days']:.0f} (the none arm has no headline block and is cheaper)")""")

md("""## 4. The three arms, once each

Set `RUN_V2 = True` in the first cell. Each cell is one arm and can be rerun on its own.""")
code("""if not RUN_V2: raise SystemExit("RUN_V2 is False: read the projection, then set it to True in the first cell.")
v2 = {}
v2["none"] = play(player("none"))""")
code("""if not RUN_V2: raise SystemExit("RUN_V2 is False")
v2["real"] = play(player("real"))""")
code("""if not RUN_V2: raise SystemExit("RUN_V2 is False")
v2["shuffled"] = play(player("shuffled"))""")

md("""## 5. v1 against v2

Everything saved so far, read back and summarised; then the pre-registered rule applied.""")
code("""base = run(md_, [Flat(), BuyAndHold()], START, END)
null = random_traders_cached(md_, RESULTS, START, END)
saved = collect_saved(RESULTS)
export_summary({**saved, **base}, null, SUMMARY, {**span, "window_start": START, "window_end": END, "arms": ARMS,
                                                 "versions": ["v1", "v2 (GPT-5.1 only)"], "run_date": str(pd.Timestamp.today().date())})
S = load_summary(ROOT, "summary")
V1 = [f"gpt-5-1_P2_{a}" for a in ARMS if f"gpt-5-1_P2_{a}" in saved]
V2 = [f"gpt-5-1_P2v2_{a}" for a in ARMS if f"gpt-5-1_P2v2_{a}" in saved]
rows = []
for n in V1 + V2:
    r = saved[n]; pm, tm, fs = pnl_metrics(r["balance"]), trade_metrics(r["trades"], r["log"]), forecast_scores(r["log"])
    rows.append({"player": LABELS[n], "return": f"{pm['total_return']:+.1%}", "beats random (in 100)": round(S.value(LABELS[n], "beats_random")),
                 "trades": tm["n_trades"], "days in cash": tm["days_flat"], "half-size days": tm.get("days_half", 0),
                 "worst drop": f"{pm['max_drawdown']:.0%}", "Brier skill": round(fs["brier_skill"], 3), "direction right": f"{fs['hit_rate']:.0%}"})
display(pd.DataFrame(rows).set_index("player"))
if {"gpt-5-1_P2v2_real", "gpt-5-1_P2v2_shuffled", "gpt-5-1_P2_real"} <= set(saved):
    ret = lambda n: saved[n]["balance"].iloc[-1] / 10_000 - 1
    a, b = ret("gpt-5-1_P2v2_real") > ret("gpt-5-1_P2_real"), ret("gpt-5-1_P2v2_real") > ret("gpt-5-1_P2v2_shuffled")
    print(f"\\nPre-registered rule: v2 real beats v1 real: {a}; v2 real beats v2 shuffled: {b}  ->  v2 counts as better: {a and b}")""")
code("""if V2: pnl_chart(S, [LABELS[n] for n in V1 + V2] + ["Hold oil all year"], "GPT-5.1, v1 and v2 by arm: cumulative P&L, USD"); plt.show()""")
code("""if V2: luck_chart(S, [LABELS[n] for n in V1 + V2] + ["Do nothing (cash)", "Hold oil all year"]);""")

md("""## 6. What v2 found

*[To write after the run.]*""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "04_v2_runs.ipynb"
nbf.write(nb, out)
print("wrote", out)
