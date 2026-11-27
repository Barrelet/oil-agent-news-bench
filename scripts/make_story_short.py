"""Generates notebooks/news_story_short.ipynb: the story in six charts.

    python scripts/make_story_short.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))        # noqa: E731

md("""# Does the news help an AI trade oil? The short version

The October 2026 trilogy ([oil-agent-bench](https://github.com/Barrelet/oil-agent-bench)) gave AI models a year of WTI prices and nothing else. No player called the next day better than a coin. The objection was immediate: a trader has the news. This repository gives the same players the day's oil headlines.

Six charts, read in order. Everything is computed from the saved runs in `data/`, no model is called. The seven working notebooks hold the detail, `news_story_full_3.ipynb` the long version.

**The game, in one paragraph.** WTI front month, a $10,000 paper account, one decision a day at the close (long, short or flat, the whole account), filled at the next open, 0.02% per fill, a disaster stop the game sets and the player cannot move. Each day the player also states its chance that oil closes higher tomorrow. Window: 1 December 2025 to 30 September 2026, 208 decisions. Player: GPT-5.1 with Prompt 2, its best prompt in October, unchanged. Three arms: `none` (no headlines), `real` (the day's own headlines, published before the 14:30 New York settlement), `shuffled` (another day's headlines by a fixed mapping). The headline text stays on the author's machine. The repository carries the code, the daily counts, the shuffle mapping and every answer the models gave.""")

code("""import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from oilnews import rules
from oilnews.data import Market, load_or_download
from oilnews.replay import collect_saved, decision_dates
from oilnews.metrics import forecast_scores, pnl_metrics, trade_metrics

RESULTS, NEWS, FIG = ROOT / "data" / "results", ROOT / "data" / "news", ROOT / "notebooks" / "figures"
FIG.mkdir(exist_ok=True)
runs = collect_saved(RESULTS)
md_ = Market.from_raw(load_or_download(ROOT / "data" / "wti_daily.csv"), adjust_rolls=rules.ADJUST_ROLLS)
close = md_.bars["close"]
SIDE = {"long": 1, "short": -1, "flat": 0, "half_long": 0.5, "half_short": -0.5}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
C = {"none": "#8a8987", "real": "#9c3c14", "shuffled": "#163f7a", "green": "#1baf7a", "orange": "#eb6834"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "font.size": 10.5})
print(f"{len(runs)} saved runs:", ", ".join(sorted(runs)))


def ret(n): return runs[n]["balance"].iloc[-1] / 10_000 - 1
def log(n): return runs[n]["log"].set_index("decision_date")
def edge(a, b):
    \"\"\"Run a against run b on the days they want different positions: next-day return x (position a - position b).\"\"\"
    A, B = log(a), log(b); r = B["next_close"] / B["close"] - 1
    pa, pb = A["wanted"].map(SIDE), B["wanted"].map(SIDE)
    return ((pa - pb) * r)[pa != pb]
def load_scores():
    \"\"\"The judge answers in integers on −2..+2 (surprise 0..2). Everything is shown on −1..+1 (surprise 0..1): divide by 2.
    The bin: bullish at +0.25 or more, bearish at −0.25 or less, neutral between.\"\"\"
    s = pd.read_csv(NEWS / "judge_scores.csv", index_col=0)
    for k in ("supply", "demand", "surprise", "net", "net_spread"):
        s[k] = s[k] / 2
    s["bin"] = pd.cut(s["net"], [-9, -0.25, 0.25, 9], labels=["bearish", "neutral", "bullish"])
    return s
def post_figure(fig, name, note):
    fig.text(0.01, -0.03, note, fontsize=8, color=INK2, ha="left", va="top")
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white"); print("saved", (FIG / name).relative_to(ROOT))""")

md("""## 1. What the news was

One year of oil headlines, 3,552 stories on the 208 trading days after one copy per story and the price reports set aside. The curated corpus that holds them (`data/master-news-data/`, text local only) labels each article with a driver and a signal from −1 (bearish for crude) to +1 (bullish). An article counts as bullish above +0.1 and bearish below −0.1. These labels describe the feed. They were never shown to any model in the experiment.""")
code("""MASTER = ROOT / "data" / "master-news-data" / "master-news-data_daily_top.csv"
if MASTER.exists():
    m = pd.read_csv(MASTER, low_memory=False)
    m = m[(m["day"] >= "2025-12-01") & (m["day"] <= "2026-09-30")].copy()
    m["month"] = pd.to_datetime(m["day"]).dt.to_period("M").dt.to_timestamp()
    drivers = {"supply_disruption": "supply disruption", "sanctions_geopolitics": "sanctions and geopolitics", "price_report": "price report (set aside)",
               "opec_policy": "OPEC+ policy", "inventories": "inventories", "demand_macro": "demand and macro", "other": "other"}
    dcol = {"supply disruption": "#9c3c14", "sanctions and geopolitics": "#eb6834", "OPEC+ policy": "#163f7a", "inventories": "#2a78d6",
            "demand and macro": "#1baf7a", "other": "#b5b4b0", "price report (set aside)": "#e6e5e1"}
    g = m.assign(driver=m["driver"].map(drivers)).groupby(["month", "driver"]).size().unstack(fill_value=0)[list(dcol)]
    print(f"{len(m):,} stories in the window from the curated corpus")
else:
    print("the curated corpus is not on this machine (text stays local)")""")
code("""if MASTER.exists():
    m2 = m[m["driver"] != "price_report"].copy()
    m2["driver"] = m2["driver"].map(drivers)
    m2["tone"] = pd.cut(m2["s"], [-9, -0.1, 0.1, 9], labels=["bearish", "neutral", "bullish"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, b in zip(axes, ("bullish", "bearish")):
        g = m2[m2["tone"] == b]["driver"].value_counts()
        small = g[g / g.sum() < 0.03].index.difference(["other"])          # slices under 3% fold into "other" so the labels stay legible
        g = g.drop(small).add(pd.Series({"other": g[small].sum()}), fill_value=0).astype(int)
        g = g[[d for d in dcol if d in g.index]]
        ax.pie(g, labels=[f"{k}\\n{v / g.sum():.0%}" for k, v in g.items()], colors=[dcol[k] for k in g.index], startangle=90, counterclock=False,
               wedgeprops={"linewidth": 1.5, "edgecolor": "white"}, textprops={"fontsize": 9.5, "color": INK})
        ax.set_title(f"{b} articles ({g.sum():,} of {len(m2):,})", loc="left", fontsize=12, color=INK)
    fig.suptitle("What bullish articles and bearish articles were about (driver label, price reports excluded)", x=0.01, ha="left", fontsize=13, color=INK)
    plt.tight_layout(); plt.show()
    print("articles by tone:", m2["tone"].value_counts().to_dict())
    display(m2.groupby(["tone", "driver"], observed=True).size().unstack(fill_value=0).pipe(lambda t: (t.T / t.sum(axis=1)).T.round(2)))""")
md("""**Which countries.** No model: a fixed word list over the title and the first 800 characters, printed in the cell. An article naming several countries counts once for each.""")
code("""COUNTRIES = {
    "United States": r"\\b(u\\.?s\\.?|united states|america|american|washington|trump|white house|texas|permian)\\b",
    "Iran": r"\\b(iran|iranian|tehran|hormuz)\\b", "Saudi Arabia": r"\\b(saudi|aramco|riyadh)\\b", "Russia": r"\\b(russia|russian|moscow|kremlin|urals|rosneft|lukoil)\\b",
    "China": r"\\b(china|chinese|beijing)\\b", "India": r"\\b(india|indian|new delhi|reliance|mangalore)\\b", "Israel": r"\\b(israel|israeli|tel aviv)\\b",
    "Iraq": r"\\b(iraq|iraqi|baghdad|basra)\\b", "UAE": r"\\b(uae|emirates|abu dhabi|adnoc|fujairah)\\b", "Qatar": r"\\b(qatar|qatari|doha)\\b",
    "Kuwait": r"\\b(kuwait|kuwaiti)\\b", "Venezuela": r"\\b(venezuela|venezuelan|pdvsa|caracas)\\b", "Ukraine": r"\\b(ukraine|ukrainian|kyiv)\\b",
    "Libya": r"\\b(libya|libyan)\\b", "Nigeria": r"\\b(nigeria|nigerian)\\b", "Kazakhstan": r"\\b(kazakh|kazakhstan|cpc pipeline|tengiz)\\b",
    "Canada": r"\\b(canada|canadian|alberta)\\b", "Brazil": r"\\b(brazil|brazilian|petrobras)\\b", "Guyana": r"\\b(guyana)\\b",
    "Yemen": r"\\b(yemen|houthi|houthis|red sea)\\b", "Norway": r"\\b(norway|norwegian|equinor)\\b", "United Kingdom": r"\\b(britain|british|uk|london|north sea)\\b",
}
COUNTRIES = {k: v.replace("(", "(?:") for k, v in COUNTRIES.items()}
if MASTER.exists():
    blob = (m2["title"].fillna("") + " " + m2["text"].fillna("")).str.lower()
    hits = pd.DataFrame({c: blob.str.contains(rx, regex=True) for c, rx in COUNTRIES.items()}, index=m2.index)
    print(f"{(hits.sum(axis=1) > 0).mean():.0%} of the articles name at least one country on the list, {hits.sum(axis=1).mean():.1f} on average")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    pal = plt.get_cmap("tab20").colors
    allc = hits.sum().sort_values(ascending=False).index
    ccol = {c: pal[i % 20] for i, c in enumerate(allc)}; ccol["other"] = "#b5b4b0"
    for ax, b in zip(axes, ("bullish", "bearish")):
        g = hits[m2["tone"] == b].sum().sort_values(ascending=False)
        g = g[g > 0]
        small = g[g / g.sum() < 0.03].index
        g = pd.concat([g.drop(small), pd.Series({"other": g[small].sum()})]).astype(int)
        ax.pie(g, labels=[f"{k}\\n{v / g.sum():.0%}" for k, v in g.items()], colors=[ccol[k] for k in g.index], startangle=90, counterclock=False,
               wedgeprops={"linewidth": 1.5, "edgecolor": "white"}, textprops={"fontsize": 9, "color": INK})
        ax.set_title(f"{b} articles: {g.sum():,} country mentions", loc="left", fontsize=12, color=INK)
    fig.suptitle("Which countries the bullish and the bearish articles talk about (word list, price reports excluded)", x=0.01, ha="left", fontsize=13, color=INK)
    plt.tight_layout(); plt.show()
    t = pd.DataFrame({b: hits[m2["tone"] == b].sum() for b in ("bullish", "bearish")})
    display((t / t.sum()).round(3).sort_values("bullish", ascending=False).head(12).style.format("{:.1%}"))""")
md("""The bullish half of the year's news is barrels being taken away (supply disruption, Iran, the Gulf). The bearish half is where OPEC+, demand, inventories, India, Russia and Venezuela appear: supply coming back and finding buyers.""")

md("""## 2. The model reads the news correctly

GPT-5.1 is shown one day's headlines and nothing else (no prices, no date) and returns four scores: supply, demand, surprise and a net view, asked three times and averaged. Shown here on −1 to +1. A day is **bullish** when the net score is +0.25 or more, **bearish** at −0.25 or less, **neutral** between. Every trading day, binned, on the price:""")
code("""s = load_scores()
BINS = [-9, -0.25, 0.25, 9]; LABELS3 = ["bearish", "neutral", "bullish"]; BCOL = {"bearish": C["real"], "neutral": "#8a8987", "bullish": C["green"]}
s["bin"] = pd.cut(s["net"], BINS, labels=LABELS3)
dates = pd.to_datetime(s.index); pos = [close.index.get_loc(t) for t in dates]
s["today"] = [close.iloc[i] / close.iloc[i - 1] * 100 - 100 for i in pos]
s["past 5 days"] = [close.iloc[i] / close.iloc[i - 5] * 100 - 100 for i in pos]
s["tomorrow"] = [close.iloc[i + 1] / close.iloc[i] * 100 - 100 if i + 1 < len(close) else np.nan for i in pos]
s["next 5 days"] = [close.iloc[i + 5] / close.iloc[i] * 100 - 100 if i + 5 < len(close) else np.nan for i in pos]
tab = s.groupby("bin", observed=True).agg(days=("net", "size"), supply=("supply", "mean"), demand=("demand", "mean"), surprise=("surprise", "mean"),
                                           move_past_5_days=("past 5 days", "mean"), move_today=("today", "mean"), move_tomorrow=("tomorrow", "mean"),
                                           move_next_5_days=("next 5 days", "mean")).round(2)
display(tab)
print("share of days that oil rose the next day, by bin:", {b: f"{(s.loc[s['bin'] == b, 'tomorrow'] > 0).mean():.0%}" for b in LABELS3})""")
code("""# the bins through the year, against the price
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(close.loc[dates[0]:dates[-1]].index, close.loc[dates[0]:dates[-1]], color=INK, lw=1.2, label="WTI close")
for b in LABELS3:
    d = s[s["bin"] == b]
    ax.scatter(pd.to_datetime(d.index), close.loc[pd.to_datetime(d.index)], s=18 + 30 * d["surprise"], color=BCOL[b], alpha=0.8, lw=0,
               label=f"{b} day ({len(d)}), size = surprise")
ax.set_ylabel("WTI, USD"); ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.set_title("Every trading day binned by the reader: bullish, neutral or bearish headlines, on the price", loc="left", fontsize=13, color=INK)
plt.show()""")
md("""This is the positive result of the project. Bullish days sit on the rises and bearish days on the falls: the three readings agree two times in three, and the reader's score tracks what oil did that day and over the previous week. A language model handed a day's headlines reads them the way an analyst would.""")

md("""## 3. But the headlines did not make the trader better

The same model, trading, with three news feeds.""")
code("""arms = {"none": "no news", "real": "the day's headlines", "shuffled": "another day's headlines"}
fig, ax = plt.subplots(figsize=(12, 6.75))
for a, lab in arms.items():
    b = runs[f"gpt-5-1_P2_{a}"]["balance"] - 10_000
    ax.plot(b.index, b, color=C[a], lw=2.2, label=f"{lab}   {b.iloc[-1]:+,.0f} ({b.iloc[-1] / 1e4:+.0%})")
hold = (close.loc[b.index[0]:b.index[-1]] / close.loc[b.index[0]] - 1) * 10_000
ax.plot(hold.index, hold, color=INK2, lw=1.2, ls="--", label=f"hold oil   {hold.iloc[-1]:+,.0f} ({hold.iloc[-1] / 1e4:+.0%})")
ax.axhline(0, color=INK2, lw=0.8); ax.grid(axis="y", color=GRID)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+,.0f}"))
ax.set_title("GPT-5.1 trading WTI for ten months, $10,000 account: same model, same prompt, three news feeds", loc="left", fontsize=13, color=INK)
ax.set_ylabel("P&L, USD"); ax.legend(frameon=False, fontsize=11, loc="upper left")
post_figure(fig, "post1_three_arms.png", "1 Dec 2025 to 30 Sep 2026, 208 decisions, one run per arm (see post 2). github.com/Barrelet/oil-agent-news-bench")
plt.show()""")
code("""rows = []
for k, model in (("gpt-5-1_P2", "GPT-5.1"), ("qwen3-8b_P3", "Qwen3 8B")):
    for a in arms:
        n = f"{k}_{a}"; fs = forecast_scores(runs[n]["log"]); tm = trade_metrics(runs[n]["trades"], runs[n]["log"])
        text = runs[n]["log"]["reasoning"].fillna("")
        cites = text.str.contains(r"opec|iran|hormuz|sanction|tanker|inventor|supply|output|saudi|russia|ukrain|headline|news|strait|ceasefire|strike", case=False).mean()
        e = edge(n, f"{k}_none") if a != "none" else None
        rows.append({"model": model, "arm": arms[a], "return": f"{ret(n):+.1%}", "Brier skill": f"{fs['brier_skill']:+.3f}",
                     "direction right": f"{fs['hit_rate']:.0%}", "trades": tm["n_trades"], "days in cash": tm["days_flat"],
                     "days deciding differently from no news": "" if e is None else f"{len(e)} of 208",
                     "answers citing the news": f"{cites:.0%}"})
t1 = pd.DataFrame(rows).set_index(["model", "arm"]); t1""")
md("""The headlines changed what the model did on a quarter to a third of the days, and another day's headlines changed as many: the model reacts to the presence of text. The stated chance of a rise did not improve in any arm (Brier skill at zero), nor with more context (notebook 04), nor with a curated feed (notebook 05). The P&L moved, which raises the next question.""")

md("""## 4. And the P&L differences were the dice

GPT-5.1 with the curated feed and without news, seeds 7, 8 and 9. Same prompt, same days.""")
code("""seeds = {"none": ["gpt-5-1_P2_none", "gpt-5-1_P2_none_s8", "gpt-5-1_P2_none_s9"],
         "real": ["gpt-5-1_P2v3_real", "gpt-5-1_P2v3_real_s8", "gpt-5-1_P2v3_real_s9"]}
fig, ax = plt.subplots(figsize=(12, 6.75))
for a, names in seeds.items():
    for i, n in enumerate(names):
        b = runs[n]["balance"] - 10_000
        ax.plot(b.index, b, color=C["none"] if a == "none" else C["green"], lw=1.8, alpha=0.95,
                label=("no news, three runs" if a == "none" else "with the news, three runs") if i == 0 else None)
        ax.annotate(f" {b.iloc[-1] / 1e4:+.0%}", (b.index[-1], b.iloc[-1]), fontsize=10, color=C["none"] if a == "none" else C["green"], va="center")
ax.axhline(0, color=INK2, lw=0.8); ax.grid(axis="y", color=GRID)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+,.0f}"))
ax.set_title("The same model, the same prompt, the same 208 days, run three times: with and without the news", loc="left", fontsize=13, color=INK)
ax.set_ylabel("P&L, USD"); ax.legend(frameon=False, fontsize=11, loc="upper left")
post_figure(fig, "post2_seeds.png", "GPT-5.1, Prompt 2, seeds 7, 8, 9. Only the random seed differs between the three runs of each colour. github.com/Barrelet/oil-agent-news-bench")
plt.show()""")
code("""r = {a: [ret(n) for n in names] for a, names in seeds.items()}
for a in r: print(f"{a:<5} returns {', '.join(f'{x:+.1%}' for x in r[a])}   mean {np.mean(r[a]):+.1%}   spread {(max(r[a]) - min(r[a])) * 100:.0f} points")
pooled = pd.concat([edge(seeds["real"][i], seeds["none"][i]) for i in range(3)])
print(f"\\nnews against no news, same seed, on the days they differ, three pairs pooled: {len(pooled)} days, "
      f"{(pooled > 0).sum()} better, {(pooled < 0).sum()} worse, net {pooled.sum() * 1e4:+,.0f} per $10k, t = {pooled.mean() / pooled.std() * np.sqrt(len(pooled)):.2f}")
grid = pd.DataFrame({f"no news s{sn}": {f"news s{sr}": round(edge(seeds['real'][i], seeds['none'][j]).sum() * 1e4) for i, sr in enumerate((7, 8, 9))} for j, sn in enumerate((7, 8, 9))})
print(f"every news run against every no-news run, net per $10k on the days they differ: positive in {(grid > 0).sum().sum()} of 9\\n"); grid""")
md("""Without the news, three runs span 27 points. With the news, 64. The gap between the two arms sits inside the noise of one arm. Pooled over the three seed pairs, the news arm was better on 98 of the days where the two disagreed and worse on 111. Any AI trading result reported from one run, including the October figures, is one draw from a spread like this.""")

md("""## 5. Why: the news is in the price by the close

The reader's score against what oil did that day, and against what it does tomorrow.""")
code("""s = load_scores()
dates = pd.to_datetime(s.index); pos = [close.index.get_loc(t) for t in dates]
d = pd.DataFrame({"net": s["net"].to_numpy(),
                  "today": [close.iloc[i] / close.iloc[i - 1] * 100 - 100 for i in pos],
                  "past 5 days": [close.iloc[i] / close.iloc[i - 5] * 100 - 100 for i in pos],
                  "tomorrow": [close.iloc[i + 1] / close.iloc[i] * 100 - 100 if i + 1 < len(close) else np.nan for i in pos]}, index=dates)
corr = d.corr()["net"]
print(f"{len(s)} days scored, three runs each; the three runs agree exactly on the net score on {(s['net_spread'] == 0).mean():.0%} of days")
print(f"correlation of the reader's net score with the move of the past 5 days {corr['past 5 days']:+.2f}, today {corr['today']:+.2f}, tomorrow {corr['tomorrow']:+.2f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 6.75), sharey=True)
rng = np.random.default_rng(1)
for ax, col, colr, title in ((axes[0], "today", C["green"], f"what oil did TODAY        correlation {corr['today']:+.2f}"),
                             (axes[1], "tomorrow", C["real"], f"what oil does TOMORROW    correlation {corr['tomorrow']:+.2f}")):
    x = d["net"] + rng.uniform(-0.06, 0.06, len(d))
    ax.scatter(x, d[col], s=22, color=colr, alpha=0.55, lw=0)
    g = d.groupby((d["net"] * 2).round() / 2)[col].mean()
    ax.plot(g.index, g.values, color=INK, lw=2.2, marker="o", ms=6, label="average by score")
    ax.axhline(0, color=INK2, lw=0.8); ax.grid(axis="y", color=GRID)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1]); ax.set_xticklabels(["−1\\nbearish", "−0.5", "0\\nno view", "+0.5", "+1\\nbullish"])
    ax.set_title(title, loc="left", fontsize=12.5, color=INK)
fig.supxlabel("the reader's score for the day's headlines", fontsize=10.5, color=INK2)
axes[0].set_ylabel("WTI move, %"); axes[0].legend(frameon=False, loc="upper left")
fig.suptitle("GPT-5.1 reads the day's oil headlines and scores them from −1 (bearish) to +1 (bullish). The score matches today's move, not tomorrow's.",
             x=0.01, ha="left", fontsize=13, color=INK)
post_figure(fig, "post3_reader.png", "208 trading days, 1 Dec 2025 to 30 Sep 2026. Headlines published before the 14:30 New York settlement, scored by GPT-5.1 three times and averaged. github.com/Barrelet/oil-agent-news-bench")
plt.show()""")
md("""The score matches today's move (+0.31) and the previous week's (+0.44). Against tomorrow: +0.01. A regression fit day by day on the scores is right 53% of the time out of sample, no better than prices alone or than shuffled scores (notebook 07). The headlines describe the move already made. By the close it is in the price.

## The three sentences

1. A language model reads oil news correctly: its reading of the day's headlines matches what oil did that day.
2. That reading has no bearing on tomorrow, because by the close the news is in the price. Headlines changed the trader's decisions and not its forecast, and another day's headlines changed as many.
3. One run of a language-model trader is one draw: the same player spans 27 to 64 points across seeds, more than any effect claimed.

Use the model to read, not to forecast. One asset, one year, 208 days, two models: a null here means "less than about 58% right, if anything", not "nothing". Nothing here is advice.""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "news_story_short.ipynb"
nbf.write(nb, out)
print("wrote", out)
