"""Generates notebooks/news_story_full_3.ipynb: the three posts, plus the news pipeline and the reader's tagging shown in full.

    python scripts/make_story_full_3.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))        # noqa: E731

md("""# Does the news help an AI trade oil? The story in three posts, with the news work shown

The October 2026 trilogy ([oil-agent-bench](https://github.com/Barrelet/oil-agent-bench)) gave AI models a year of WTI prices and nothing else. No player called the next day better than a coin. The objection was immediate: a trader has the news. This repository gives the same players the day's oil headlines and asks whether anything changes.

This notebook reads back every saved run and produces the three charts and the numbers of the three posts. It calls no model and costs nothing. The seven working notebooks (`01` to `07`) hold the detail and the pre-registrations.

| Post | Question | Notebooks |
|---|---|---|
| 1. I gave the AI the news | Do headlines change what the model does, and does it matter whether they are real? | 01, 02, 03 (04, 05 for the variants) |
| 2. Then I ran it again | How much of a single run is the dice? | 06 |
| 3. The model reads fine, the market is faster | Can the model read the news, and does the reading predict anything? | 07 |

**The game, in one paragraph.** WTI front month, a $10,000 paper account, one decision a day at the close (long, short or flat, the whole account), filled at the next open, 0.02% per fill, a disaster stop at three ATRs capped at 15% that the game sets and the player cannot move. Each day the player also states its chance that oil closes higher tomorrow, scored with the Brier score against always saying 50%. Window: 1 December 2025 to 30 September 2026, 208 decisions. Players: GPT-5.1 with Prompt 2 and Qwen3 8B with Prompt 3, each model's best prompt in October, unchanged. Three arms per player: `none` (no headlines), `real` (the day's own headlines, published before the 14:30 New York settlement), `shuffled` (another day's headlines by a fixed mapping). The headline text stays on the author's machine. The repository carries the code, the daily counts, the shuffle mapping and every answer the models gave.""")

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


# ---------------------------------------------------------------- the news itself
md("""## Before any model: the news, day by day

Every trading day gets one digest built by fixed rules (`oilnews/news.py`): articles seen before the 14:30 New York settlement count for that day, later ones roll to the next trading day, one copy per story, video sites out, and headlines that only report the day's price move ("Oil slips 1% as...") set aside, because the player already has the prices. The text never leaves this machine. What can be shown is the shape of the feed: how many stories a day, how many were tape, and what they were about.""")
code("""counts = pd.read_csv(NEWS / "news_daily_counts_v3.csv", parse_dates=["decision_date"]).set_index("decision_date")
fig, ax = plt.subplots(figsize=(12, 4.2))
ax.bar(counts.index, counts["n_articles"], color="#d9d8d4", width=1.0, label="stories collected for the day")
ax.bar(counts.index, counts["n_articles"] - counts["n_price_reports"], color="#b5b4b0", width=1.0, label="of which not a price report")
ax.bar(counts.index, counts["n_shown"], color=C["green"], width=1.0, label="shown to the player (at most 12)")
ax.set_ylabel("stories per trading day"); ax.legend(frameon=False, loc="upper left", ncol=3)
ax.set_title("Stories per trading day, and how many reach the player", loc="left", fontsize=13, color=INK)
plt.show()
print(f"{len(counts)} trading days: {counts['n_articles'].sum():,} stories, {counts['n_price_reports'].sum():,} set aside as price reports "
      f"({counts['n_price_reports'].sum() / counts['n_articles'].sum():.0%}), {counts['n_shown'].sum():,} shown, {counts['n_shown'].mean():.1f} a day on average")""")
md("""**What the stories were about.** The curated corpus (`data/master-news-data/`, text local only) carries a topic and a driver label for each story. They are used here only to describe the feed. They were never shown to the trader or to the reader.""")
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
    fig, ax = plt.subplots(figsize=(12, 5))
    bottom = np.zeros(len(g))
    for col in g.columns:
        ax.bar(g.index, g[col], bottom=bottom, width=25, color=dcol[col], label=col); bottom += g[col].to_numpy()
    ax.set_title("What the stories were about, by month: the driver label of each story in the curated corpus", loc="left", fontsize=13, color=INK)
    ax.set_ylabel("stories"); ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper right"); plt.show()
    top = m["topic"].value_counts().head(10).rename("stories").to_frame(); display(top)
else:
    print("the curated corpus is not on this machine (text stays local): this cell shows the topic mix only where it is")""")

md("""**What bullish articles and bearish articles were made of.** The curated corpus carries, for each article, a signal `s` from −1 (bearish for crude) to +1 (bullish) written by the pipeline that built it. An article is *bullish* here when `s` is above +0.1, *bearish* below −0.1, in between it is neutral. The two pies show the driver labels of the bullish and of the bearish articles in the window, price reports excluded. These labels describe the feed and were never shown to the trader or to the reader.""")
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

md("""**Which countries the bullish and the bearish articles talk about.** No model here: a fixed word list over the title and the first 800 characters (the list is in the cell). An article can name several countries and counts once for each. Slices under 3% fold into "other".""")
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

# ---------------------------------------------------------------- post 1
md("""## Post 1 — I gave the AI the news

Same game, same players, three arms. The chart is GPT-5.1, the table is both models.""")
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
code("""# the two variants of the GPT-5.1 news player, one sentence each
print("v2 (half positions, five-day memory, bigger digest, medium reasoning), notebook 04:")
for a in arms: print(f"   {arms[a]:<24} {ret(f'gpt-5-1_P2v2_{a}'):+.1%}   Brier skill {forecast_scores(runs[f'gpt-5-1_P2v2_{a}']['log'])['brier_skill']:+.3f}")
print("v3 (a curated corpus ranked by relevance, the v1 player), notebook 05:")
for a in ("real", "shuffled"): print(f"   {arms[a]:<24} {ret(f'gpt-5-1_P2v3_{a}'):+.1%}   Brier skill {forecast_scores(runs[f'gpt-5-1_P2v3_{a}']['log'])['brier_skill']:+.3f}")""")
md("""**What post 1 says.** The headlines changed what the model did on a quarter to a third of the days, and another day's headlines changed as many: the model reacts to the presence of text. GPT-5.1 named the news in 98% of its answers. The forecast, the stated chance of a rise, did not improve in any arm of either model, nor with more context (v2), nor with a curated feed (v3). The P&L moved, which raises the question post 2 answers.""")

# ---------------------------------------------------------------- post 2
md("""## Post 2 — Then I ran it again

GPT-5.1, the v3 news feed and no news, seeds 7, 8 and 9. Same prompt, same days.""")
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
code("""fs = pd.DataFrame({n: forecast_scores(runs[n]["log"]) for a in seeds for n in seeds[a]}).T[["brier_skill", "hit_rate"]].round(3)
fs.index = [f"{'no news' if 'none' in n else 'news'}, seed {n[-1] if n.endswith(('8', '9')) else 7}" for n in fs.index]; fs""")
md("""**What post 2 says.** Without the news, three runs span 27 points. With the news, 64. The 19-point gap between the two arms in notebook 05 sat inside the noise of one arm. Pooled over the three seed pairs, the news arm was better on 98 of the days where the two disagreed and worse on 111. Every one of the six runs has forecast skill at or below zero. Any AI trading result reported from one run, including the October figures, is one draw from a spread like this.""")


# ---------------------------------------------------------------- the reader's tagging, shown
md("""## The reader at work: four tags per day, then a bin

Before post 3's result, the work itself. GPT-5.1 is shown one day's headlines and nothing else (no prices, no date) and returns four integers on fixed scales. It is asked three times (seeds 7, 8, 9) and the scores are averaged. The instructions, in full:""")
code("""from oilnews.judge import JUDGE_SYSTEM
print(JUDGE_SYSTEM)""")
code("""s = load_scores()
fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
for ax, (k, lab, lo, hi) in zip(axes, (("supply", "supply: looser −1 ... +1 tighter", -1, 1), ("demand", "demand: weaker −1 ... +1 stronger", -1, 1),
                                       ("surprise", "surprise: routine 0 ... 1 shock", 0, 1), ("net", "net: bearish −1 ... +1 bullish", -1, 1))):
    ax.hist(s[k], bins=np.arange(lo - 1 / 12, hi + 0.17, 1 / 6), color=C["green"] if k == "net" else "#8a8987", edgecolor="white")
    ax.set_title(lab, loc="left", fontsize=10); ax.set_xticks([lo, (lo + hi) / 2, hi] if lo < 0 else [0, 0.5, 1])
axes[0].set_ylabel("days")
fig.suptitle("The four scores over 208 days, shown on −1 to +1 (averages of three readings, so sixths appear)", x=0.01, ha="left", fontsize=12, color=INK)
plt.tight_layout(); plt.show()
print(f"the three readings agree exactly on the net score on {(s['net_spread'] == 0).mean():.0%} of days, within half a point on {(s['net_spread'] <= 0.5).mean():.0%}")""")
md("""**The bin.** A day is *bullish* when the averaged net score is +0.25 or more, *bearish* at −0.25 or less, *neutral* between. The rule is fixed here and used below.""")
code("""BINS = [-9, -0.25, 0.25, 9]; LABELS3 = ["bearish", "neutral", "bullish"]; BCOL = {"bearish": C["real"], "neutral": "#8a8987", "bullish": C["green"]}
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
code("""# supply against demand: where the days fall, coloured by what oil did that day
fig, ax = plt.subplots(figsize=(8, 6.5))
rng = np.random.default_rng(2)
sc = ax.scatter(s["supply"] + rng.uniform(-0.05, 0.05, len(s)), s["demand"] + rng.uniform(-0.05, 0.05, len(s)), c=s["today"].clip(-6, 6), cmap="RdYlGn",
                s=20 + 35 * s["surprise"], alpha=0.85, lw=0.3, edgecolor=INK2)
cb = plt.colorbar(sc, ax=ax); cb.set_label("WTI move that day, % (clipped at ±6)")
ax.axhline(0, color=INK2, lw=0.6); ax.axvline(0, color=INK2, lw=0.6)
ax.set_xlabel("supply score: looser  ←  →  tighter"); ax.set_ylabel("demand score: weaker  ←  →  stronger")
ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_xticks([-1, -0.5, 0, 0.5, 1]); ax.set_yticks([-1, -0.5, 0, 0.5, 1])
ax.set_title("Each day placed by its supply and demand reading, size = surprise", loc="left", fontsize=12.5, color=INK)
plt.show()
print(f"days with a supply reading of +0.5 or more: {(s['supply'] >= 0.5).sum()} ({(s['supply'] >= 0.5).mean():.0%}); demand is read as material on far fewer days: "
      f"{(s['demand'].abs() >= 0.5).sum()} days at ±0.5 or beyond")""")
code("""# the ten most bullish and the ten most bearish days, by the reader, with what oil did (dates and numbers only: the headlines stay local)
cols = ["supply", "demand", "surprise", "net", "past 5 days", "today", "tomorrow"]
print("most bullish days"); display(s.nlargest(10, "net")[cols].round(2))
print("most bearish days"); display(s.nsmallest(10, "net")[cols].round(2))""")
md("""Two things to carry into post 3. The reader is not symmetric: it finds supply news on most days and demand news rarely, which is what the year's headlines were (Iran, Hormuz, sanctions, OPEC+). And the bins line up with the move already made: bullish days follow a week in which oil rose, bearish days a week in which it fell. The next section asks whether they say anything about tomorrow.""")

# ---------------------------------------------------------------- post 3
md("""## Post 3 — The model reads fine, the market is faster

GPT-5.1 as a reader: four scores per day from the headlines alone (no prices, no date), three runs averaged. Notebook 07.""")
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
code("""g = d.groupby((d["net"] * 2).round() / 2).agg(days=("today", "size"), move_today=("today", "mean"), move_past_5_days=("past 5 days", "mean"), move_tomorrow=("tomorrow", "mean")).round(2)
g.index.name = "reader's score"; g""")
code("""# out of sample: a small regression on prices, on the reader's scores, on both (notebook 07, section 4), hit rate on 148 unseen days
from oilnews.forecast import build_table, run_all
tab = build_table(md_, decision_dates(md_, "2025-12-01", "2026-09-30"), s, horizons=(1,))
res, _ = run_all(tab, horizons=(1,), min_train=60, refit_every=5)
res[["days", "hit_rate", "brier_skill"]].round(3)""")
md("""**What post 3 says.** The model reads the news the way an analyst would: the three runs agree two times in three, and the score tracks what oil did that day (+0.31) and over the previous week (+0.44). Against tomorrow the correlation is +0.01, and a regression fit day by day on the scores is right 53% of the time out of sample, no better than prices alone or than shuffled scores. The headlines describe the move already made. By the close it is in the price. Use the model to read, not to forecast.""")

md("""## The three sentences

1. Headlines changed the model's decisions and not its forecast, and another day's headlines changed as many.
2. One run of a language-model trader is one draw: the same player spans 27 to 64 points across seeds, more than any effect claimed.
3. The model reads oil news correctly, and the reading matches today's move (0.31), not tomorrow's (0.01). The news is in the price by the close.

Caveats, stated once: one asset, one year, 208 days, which can see an edge of about 58% or more and not a smaller one. Two models. A corpus ranked by a later model in v3, disclosed in notebook 05. Nothing here is advice.""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "news_story_full_3.ipynb"
nbf.write(nb, out)
print("wrote", out)
