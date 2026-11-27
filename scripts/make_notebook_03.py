"""Generates notebooks/03_results.ipynb: what changed when the players were given the news.

    python scripts/make_notebook_03.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))        # noqa: E731

md("""# 03 — What changed when the AI was given the news

Six runs on the same 208 days (1 December 2025 to 30 September 2026): two players, three arms each. Everything here is read back from `data/results/` and `data/summary/`; no model is called.

Four questions, in the order they were fixed before the runs:
1. **Did the news make the forecasts better?** The stated chance that oil closes higher, scored against always saying 50%.
2. **Did the news change the decisions, and did it matter whether the news was real?** The shuffled arm answers the second half.
3. **What kind of trader did each model become?** Trades, days in cash, drawdowns, P&L.
4. **Does the model's reasoning show what moved it?**""")

code("""import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from oilnews.replay import collect_saved
from oilnews.metrics import forecast_scores, pnl_metrics, trade_metrics, beats
from oilnews.report import load_summary, pnl_chart, luck_chart, trades_chart, calibration_chart, scoreboard, LABELS, COLOR

RESULTS = ROOT / "data" / "results"
S = load_summary(ROOT, "summary")
runs = collect_saved(RESULTS)
PLAYERS = {"gpt-5-1_P2": "GPT-5.1 (Prompt 2)", "qwen3-8b_P3": "Qwen3 8B (Prompt 3)"}
ARMS = ["none", "real", "shuffled"]
have = {k: [f"{k}_{a}" for a in ARMS if f"{k}_{a}" in runs] for k in PLAYERS}
print("runs found:", {PLAYERS[k]: [a.split("_")[-1] for a in v] for k, v in have.items()})
print("window:", S.window)
SIDE = {"long": 1, "short": -1, "flat": 0}
plt.rcParams.update({"figure.dpi": 110})""")

md("""## 1. The scoreboard""")
code("""order = [LABELS[n] for k in PLAYERS for n in have[k]] + ["Do nothing (cash)", "Hold oil all year"]
scoreboard(S, order)""")
code("""for k, label in PLAYERS.items():
    if have[k]:
        pnl_chart(S, [LABELS[n] for n in have[k]] + ["Hold oil all year"], f"{label}: cumulative P&L, USD, by arm"); plt.show()""")

md("""## 2. Did the news make the forecasts better?

Every day each arm states its chance that oil closes higher tomorrow. Brier skill above zero means the chances beat always saying 50%; the direction is right when a chance above 0.5 is followed by a rise.""")
code("""rows = []
for k in PLAYERS:
    for n in have[k]:
        fs = forecast_scores(runs[n]["log"])
        rows.append({"player": PLAYERS[k], "arm": n.split("_")[-1], "Brier skill": round(fs["brier_skill"], 3),
                     "direction right": f"{fs['hit_rate']:.0%}", "mean chance": round(fs["mean_p_up"], 3), "distinct values": fs["distinct_values"]})
pd.DataFrame(rows).set_index(["player", "arm"])""")
code("""calibration_chart(S, [LABELS[n] for k in PLAYERS for n in have[k]]);""")
md("""The forecasts did not improve with the news for either model. Where they moved at all, they moved the wrong way: Qwen's skill went from zero to below zero with real headlines and further below with shuffled ones.""")

md("""## 3. Did the news change the decisions, and did it matter whether it was real?

For each news arm: on how many days did it want a different position from the no-news arm, how often was that a reversal (long to short or back), and on those days was its choice better or worse? "Better" is scored on the next day's return of the position it chose against the position the no-news arm chose, before costs. The t-statistic says how far the net is from what chance would produce.""")
code("""def compare(k, arm):
    n, a = runs[f"{k}_none"]["log"].set_index("decision_date"), runs[f"{k}_{arm}"]["log"].set_index("decision_date")
    ret = n["next_close"] / n["close"] - 1
    diff = a["wanted"] != n["wanted"]
    pa, pn = a["wanted"].map(SIDE), n["wanted"].map(SIDE)
    edge = ((pa - pn) * ret)[diff]
    return {"player": PLAYERS[k], "arm": arm, "days differing": int(diff.sum()), "of which reversals": int(((pa * pn) < 0).sum()),
            "better": int((edge > 0).sum()), "worse": int((edge < 0).sum()), "net per $10k": round(edge.sum() * 1e4),
            "t": round(edge.mean() / edge.std() * np.sqrt(len(edge)), 2) if len(edge) > 1 else np.nan,
            "chance correlation with none": round(a["p_up"].corr(n["p_up"]), 2)}

cmp = pd.DataFrame([compare(k, arm) for k in PLAYERS for arm in ("real", "shuffled") if f"{k}_{arm}" in runs and f"{k}_none" in runs])
cmp.set_index(["player", "arm"])""")
code("""fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, (k, label) in zip(axes, PLAYERS.items()):
    sub = cmp[cmp["player"] == label]
    ax.bar(sub["arm"], sub["days differing"], color=["#9c3c14", "#163f7a"][: len(sub)], width=0.55)
    ax.bar(sub["arm"], sub["of which reversals"], color="#0b0b0b", width=0.55, label="of which reversals")
    ax.set_title(f"{label}: days deciding differently from the no-news arm (of 208)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5)
plt.tight_layout(); plt.show()""")
md("""Two things to read here. The shuffled headlines changed as many decisions as the real ones: the models react to the presence of text, whatever it says. And the real headlines did better than the shuffled ones for both models, so the content was not nothing; the gap between real and no news is where the two models part ways.""")

md("""## 4. What kind of trader did each model become?""")
code("""rows = []
for k in PLAYERS:
    for n in have[k]:
        r = runs[n]; pm, tm = pnl_metrics(r["balance"]), trade_metrics(r["trades"], r["log"])
        tr = r["trades"]
        rows.append({"player": PLAYERS[k], "arm": n.split("_")[-1], "return": f"{pm['total_return']:+.1%}",
                     "beats random (in 100)": round(S.value(LABELS[n], "beats_random")), "trades": tm["n_trades"],
                     "days in cash": tm["days_flat"], "worst drop": f"{pm['max_drawdown']:.0%}",
                     "two best trades": round(tr["pnl"].nlargest(2).sum()) if len(tr) else 0,
                     "all other trades": round(tr["pnl"].sum() - tr["pnl"].nlargest(2).sum()) if len(tr) else 0,
                     "stopped out": tm["stopped_out"]})
pd.DataFrame(rows).set_index(["player", "arm"])""")
code("""fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, (k, label) in zip(axes, PLAYERS.items()):
    for n in have[k]:
        b = runs[n]["balance"]; m = (b.resample("ME").last() - 10_000)
        ax.plot(m.index, m.values, marker="o", ms=3, color=COLOR[LABELS[n]], label=n.split("_")[-1])
    ax.axhline(0, color="#52514e", lw=0.6); ax.set_title(f"{label}: P&L at each month end, USD", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.show()""")
code("""luck_chart(S, order);""")
md("""Every arm of both models made its money in the March 2026 spike and the June fall; the arms differ in what they did afterwards. GPT-5.1 with real headlines traded least, sat in cash on 100 days and kept its gains; its drawdown was half the no-news arm's. Qwen with headlines, real or shuffled, reversed position about thirty times on the strength of a headline and gave back more of the March gain each time the market turned. Shuffled headlines were the worst arm for both.""")

md("""## 5. Does the reasoning show what moved it?

How often each arm's written reasoning mentions anything from the news (a fixed word list: OPEC, Iran, Hormuz, sanctions, tanker, inventories, supply, output, Saudi, Russia, Ukraine, headline, news), against how often its decisions differed from the no-news arm.""")
code("""NEWS_WORDS = re.compile(r"opec|iran|hormuz|sanction|tanker|inventor|supply|output|saudi|russia|ukrain|headline|news|strait|ceasefire|strike", re.I)
rows = []
for k in PLAYERS:
    for n in have[k]:
        log = runs[n]["log"]
        text = (log["reasoning"].fillna("") + " " + log["thesis"].fillna(""))
        rows.append({"player": PLAYERS[k], "arm": n.split("_")[-1], "answers citing the news": f"{text.map(lambda s: bool(NEWS_WORDS.search(s))).mean():.0%}",
                     "words per reasoning": int(log["reasoning"].fillna("").str.split().map(len).mean())})
pd.DataFrame(rows).set_index(["player", "arm"])""")
code("""# the same day, three arms: what each said
def show_day(k, date):
    print(f"==== {PLAYERS[k]}, {date}")
    for n in have[k]:
        r = runs[n]["log"].set_index("decision_date").loc[date]
        print(f"[{n.split('_')[-1]:<8}] {r['wanted'].upper():<5} p_up {r['p_up']}  {r['reasoning']}\\n")

for k in PLAYERS:
    if f"{k}_none" in runs and f"{k}_real" in runs:
        n, a = runs[f"{k}_none"]["log"].set_index("decision_date"), runs[f"{k}_real"]["log"].set_index("decision_date")
        rev = n.index[(a["wanted"].map(SIDE) * n["wanted"].map(SIDE)) < 0]
        for d in list(rev[:2]):
            show_day(k, d)""")
md("""GPT-5.1 named the headlines in most of its answers and used them mainly as reasons to wait. Qwen named them in about one answer in seven and argued from trend and RSI in the rest, yet its decisions moved as often as GPT-5.1's. A model's explanation is not a record of what changed its mind.""")

md("""## 6. What this found

*[To write with Carl after review: the four take-homes, the caveats (one run per arm, GPT-5.1 not deterministic, two or three trades per year, one market, the filter catches most but not all tape headlines), and what would firm it up (replicating the GPT-5.1 arms with two more seeds).]*""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "03_results.ipynb"
nbf.write(nb, out)
print("wrote", out)
