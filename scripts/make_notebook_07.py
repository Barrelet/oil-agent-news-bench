"""Generates notebooks/07_judge_model.ipynb: the LLM as feature extractor, a small model fit walk-forward.

    python scripts/make_notebook_07.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))        # noqa: E731

md("""# 07 — The model reads the news, a regression makes the forecast

Notebooks 02 to 06 asked a language model to be the trader. It never turned the headlines into a forecast. This notebook splits the job the way a desk would: the language model only reads, and a small statistical model, fit on past days, makes the call.

**Fixed before the run (24 November 2026):**
- **The judge.** GPT-5.1 (training data to September 2024, before the window) reads one day's v3 digest and nothing else: no prices, no date, no position. It returns four integers: `supply` (−2 looser to +2 tighter), `demand` (−2 weaker to +2 stronger), `surprise` (0 routine to 2 shock), `net` (−2 bearish to +2 bullish). Asked three times (seeds 7, 8, 9) and averaged, since one GPT-5.1 answer is a noisy draw. The prompt is printed below.
- **The price features.** Three the trader also saw: 5-day return, 20-day return, RSI.
- **The model.** Ridge-penalised logistic regression on the direction of the close 1 and 5 sessions ahead, fit walk-forward: first fit after 60 days, refit every 5 days, predicting only days whose outcome was unknown at the fit. Three feature sets: prices only, news only, both.
- **The score.** Out-of-sample hit rate and Brier skill against 0.5 on the roughly 150 predicted days, and the mean forward return of trading the sign, as a t-statistic.
- **The control.** The news scores shuffled across days 500 times, the whole walk-forward refit each time. Where the real hit rate sits in that distribution is the p-value.
- **The rule.** The news counts as carrying forecastable information if, at either horizon, the `both` model beats the `prices` model out of sample **and** its hit rate sits above 95% of the shuffled refits.

**What this can and cannot see.** With about 150 out-of-sample days, a hit rate of 58% or more shows. A desk-sized edge of 52 to 54% does not, and a null result here means "less than that, if anything", not "nothing".

The scores (numbers only) are published as `data/news/judge_scores.csv`. The judge's one-line notes quote headlines and stay on this machine.""")

code("""import sys, os, json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from oilnews import rules
from oilnews.data import Market, load_or_download
from oilnews.backends import OpenAICompatibleBackend, load_env_file
from oilnews.replay import decision_dates, season_span
from oilnews import news
from oilnews.judge import JUDGE_SYSTEM, Judge, score_digests, average_scores, SCORES
from oilnews.forecast import build_table, run_all, walk_forward, score, shuffle_test, FEATURE_SETS, NEWS_FEATURES

START, END = "2025-12-01", "2026-09-30"
SEEDS = (7, 8, 9)
HORIZONS = (1, 5)
RUN_JUDGE = False                  # set True after the ten-day look in section 2
N_SHUFFLES = 500
PRICE_IN, PRICE_OUT = 1.25, 10.00
CACHE = ROOT / "data" / "llm_cache"
NEWS = ROOT / "data" / "news"

load_env_file(ROOT)
md_ = Market.from_raw(load_or_download(ROOT / "data" / "wti_daily.csv"), adjust_rolls=rules.ADJUST_ROLLS)
dds = decision_dates(md_, START, END)
digests3 = news.load_digests(NEWS, version=3)
assert set(digests3) >= {str(t.date()) for t in dds}, "run notebook 05 first"
print(f"{len(dds)} decision days, {len(digests3)} digests")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})""")

md("""## 1. The judge's instructions""")
code("""print(JUDGE_SYSTEM)""")

md("""## 2. Ten days by hand, then every day

The judge sees only the headline lines of the digest. Three seeds per day. The ten-day look is kept and reused by the full run.""")
code("""assert os.environ.get("OPENAI_API_KEY"), "No OPENAI_API_KEY in local_settings.py"
gpt = OpenAICompatibleBackend("https://api.openai.com/v1", "OPENAI_API_KEY", reasoning_effort="low")
assert "gpt-5.1" in gpt.list_models()

ten = {d: digests3[d] for d in sorted(digests3)[:10]}
t0 = time.time()
look = score_digests(gpt, "gpt-5.1", ten, CACHE, seeds=SEEDS)
display(look.pivot(index="decision_date", columns="seed", values="net").assign(note=look[look.seed == 7].set_index("decision_date")["note"]))
print(f"{len(look)} answers in {time.time() - t0:.0f}s; {look['valid'].mean():.0%} valid")
usd = (len(digests3) * len(SEEDS)) * (650 * PRICE_IN + 60 * PRICE_OUT) / 1e6
print(f"PROJECTION, {len(digests3)} days x {len(SEEDS)} seeds = {len(digests3) * len(SEEDS)} answers at about 650 prompt and 60 answer tokens: ≈ ${usd:.1f}")""")
code("""if not RUN_JUDGE: raise SystemExit("RUN_JUDGE is False: set it to True in the first cell to score every day.")
t0 = time.time()
scored = score_digests(gpt, "gpt-5.1", digests3, CACHE, seeds=SEEDS,
                       on_day=lambda i, n, js: print(f"\\r  {i}/{n} days, {sum(j.calls for j in js.values())} live answers, {time.time() - t0:.0f}s", end=""))
print(f"\\n{len(scored)} answers, {scored['valid'].mean():.1%} valid")
scores = average_scores(scored)
scores.to_csv(NEWS / "judge_scores.csv")                                   # numbers only: published
scored[["decision_date", "seed", "note"]].to_json(NEWS / "judge_notes.jsonl", orient="records", lines=True)   # quotes headlines: local
print("saved judge_scores.csv (published) and judge_notes.jsonl (local)")""")

md("""## 3. Does the judge read the news?

Before asking whether the scores forecast anything: do the three seeds agree, how are the scores distributed, and do they line up with the move of the same day (headlines seen before 14:30 against that day's close-to-close move, which they should partly reflect) and with the next day's move (which is the question).""")
code("""scores = pd.read_csv(NEWS / "judge_scores.csv", index_col=0)
scored = pd.read_json(NEWS / "judge_notes.jsonl", lines=True) if (NEWS / "judge_notes.jsonl").exists() else None
print(f"{len(scores)} days scored by {int(scores['n_seeds'].min())} to {int(scores['n_seeds'].max())} seeds")
print(f"seeds agree exactly on net on {(scores['net_spread'] == 0).mean():.0%} of days; mean spread {scores['net_spread'].mean():.2f} points")
c = md_.bars["close"]
same = pd.Series({d: float(c.loc[d] / c.loc[:d].iloc[-2] * 100 - 100) for d in scores.index})
nxt = pd.Series({d: float(c.loc[d:].iloc[1] / c.loc[d] * 100 - 100) if len(c.loc[d:]) > 1 else np.nan for d in scores.index})
rows = []
for k in SCORES:
    rows.append({"score": k, "mean": round(scores[k].mean(), 2), "sd": round(scores[k].std(), 2), "share zero": f"{(scores[k].round(1) == 0).mean():.0%}",
                 "corr with same-day move": round(scores[k].corr(same), 2), "corr with next-day move": round(scores[k].corr(nxt), 2)})
pd.DataFrame(rows).set_index("score")""")
code("""fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
x = pd.to_datetime(scores.index)
axes[0].plot(x, scores["net"].rolling(5).mean(), color="#1baf7a", lw=1.2, label="net, 5-day mean"); axes[0].axhline(0, color="#52514e", lw=0.6)
ax2 = axes[0].twinx(); ax2.plot(x, c.loc[scores.index].values, color="#8a8987", lw=0.8, label="WTI"); ax2.set_ylabel("WTI, USD")
axes[0].set_title("The judge's net score (5-day mean) and the price", loc="left", fontsize=10); axes[0].legend(frameon=False, loc="upper left", fontsize=8.5)
g = pd.DataFrame({"net": scores["net"].round(), "next": nxt}).dropna().groupby("net")["next"].agg(["mean", "count"])
axes[1].bar(g.index, g["mean"], color=["#9c3c14" if v < 0 else "#1baf7a" for v in g["mean"]], width=0.6)
for i, (m, n) in g.iterrows(): axes[1].text(i, m, f"n={int(n)}", ha="center", va="bottom" if m >= 0 else "top", fontsize=8)
axes[1].axhline(0, color="#52514e", lw=0.6); axes[1].set_title("Next-day return by the judge's net score, %", loc="left", fontsize=10)
plt.tight_layout(); plt.show()""")

md("""## 4. The walk-forward models

Out of sample from day 61. Each line is one feature set at one horizon.""")
code("""tab = build_table(md_, dds, scores, horizons=HORIZONS)
res, preds = run_all(tab, horizons=HORIZONS, min_train=60, refit_every=5)
res.round(3)""")
code("""fig, axes = plt.subplots(1, len(HORIZONS), figsize=(11, 3.4), sharey=False)
for ax, h in zip(np.atleast_1d(axes), HORIZONS):
    for name, colr in (("prices", "#8a8987"), ("news", "#163f7a"), ("both", "#1baf7a")):
        p = preds[(name, h)]; m = p.notna() & tab[f"fwd_{h}"].notna()
        r = (np.sign(p[m] - 0.5) * tab.loc[m, f"fwd_{h}"]) / h          # per-session return of trading the sign
        ax.plot(pd.to_datetime(r.index), r.cumsum(), color=colr, lw=1.2, label=name)
    ax.axhline(0, color="#52514e", lw=0.6); ax.set_title(f"{h}-day horizon: cumulative % from trading the sign, out of sample", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.show()""")

md("""## 5. The shuffled control

The news scores reassigned across days, 500 times, the walk-forward refit each time. The real model's hit rate against that distribution.""")
code("""rows, nulls = [], {}
for h in HORIZONS:
    for name in ("news", "both"):
        real, null = shuffle_test(tab, FEATURE_SETS[name], horizon=h, n=N_SHUFFLES, min_train=60, refit_every=5)
        nulls[(name, h)] = (real, null)
        rows.append({"model": name, "horizon": h, "real hit rate": round(real, 3), "shuffled median": round(float(np.median(null)), 3),
                     "shuffled 95th": round(float(np.percentile(null, 95)), 3), "share of shuffles at or above real": round(float((null >= real).mean()), 3)})
shuf = pd.DataFrame(rows).set_index(["model", "horizon"])
display(shuf)
verdicts = []
for h in HORIZONS:
    a = res.loc[("both", h), "hit_rate"] > res.loc[("prices", h), "hit_rate"]
    b = shuf.loc[("both", h), "share of shuffles at or above real"] < 0.05
    verdicts.append(a and b)
    print(f"{h}-day: both beats prices out of sample: {a}; both above 95% of shuffles: {b}")
print(f"\\nPre-registered rule, news carries forecastable information at either horizon: {any(verdicts)}")""")
code("""fig, axes = plt.subplots(1, len(HORIZONS), figsize=(11, 3.2))
for ax, h in zip(np.atleast_1d(axes), HORIZONS):
    real, null = nulls[("both", h)]
    ax.hist(null, bins=25, color="#d9d8d4"); ax.axvline(real, color="#9c3c14", lw=1.5, label=f"real {real:.3f}")
    ax.set_title(f"{h}-day, both: hit rate of {N_SHUFFLES} shuffled refits", loc="left", fontsize=10); ax.legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.show()""")

md("""## 6. What the judge found

*[To write after the run.]*""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "07_judge_model.ipynb"
nbf.write(nb, out)
print("wrote", out)
