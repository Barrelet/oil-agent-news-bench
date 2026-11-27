"""Generates notebooks/05_v3_ranked_news.ipynb: the v1 player on the ranked master corpus, two new arms.

    python scripts/make_notebook_05.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))        # noqa: E731

md("""# 05 — v3: the same player, a better feed

v1 (notebooks 02 and 03) fed GPT-5.1 the day's headlines, biggest outlets first. v2 (notebook 04) gave it more headlines, a memory, half positions and more thinking, and did worse. The open question: was the feed the weak part? The headlines came from a general news API, ranked by the size of the site.

**v3 changes one thing: the feed.** The stories now come from a master corpus built separately (`data/master-news-data/`), in which every article was grouped into stories (one copy per story), flagged for relevance to the crude market and ranked within its day by relevance and timeliness. The player reads the top of that ranking.

**Fixed before the run (24 November 2026):**
- Source: `master-news-data_daily_top.csv`, up to 20 stories per day. Timing on `seen_utc`, the moment the collector saw the article, under the same 14:30 New York cutoff as v1. Government items with crawl delays roll to the next trading day.
- Digest: the day's stories in `daily_rank` order after the v1 tape filter, at most 12 headlines in about 900 tokens, title plus the first sentence of the article. No memory block.
- Player: GPT-5.1, Prompt 2, `reasoning_effort="low"`, three positions, seed 7. Exactly the v1 player, so only the feed differs.
- Arms: `real` and `shuffled` (the v1 shuffle mapping). The `none` arm is v1's, unchanged, since nothing in it depends on the feed.
- **Success rule:** v3 counts as better if, on the day-by-day test of notebook 03, v3 real beats v3 shuffled and v3 real beats v1 real. Brier skill is reported alongside.

**The caveat, stated up front.** The ranking in the master corpus uses relevance scores written by a language model trained after the test year. Choosing what the trader reads with such a ranking is not hindsight-free: it can favour stories that turned out to matter. The decision was to run it as is. If this feed does not help, the caveat does not matter. If it helps, a second pass with a ranking that uses no model field (story breadth, source quality, timeliness) is the check.""")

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
from oilnews.backends import OpenAICompatibleBackend, load_env_file
from oilnews.replay import run, decision_dates, season_span, end_after, collect_saved
from oilnews.metrics import random_traders_cached, forecast_scores, pnl_metrics, trade_metrics
from oilnews.live import LiveView
from oilnews.report import export_summary, load_summary, scoreboard, pnl_chart, luck_chart, LABELS, COLOR
from oilnews import news

START, END = "2025-12-01", "2026-09-30"
ARMS = ["none", "real", "shuffled"]
RUN_V3 = False                     # set True after reading the projection in section 4
PRICE_IN, PRICE_OUT = 1.25, 10.00  # GPT-5.1 list prices, USD per million tokens
CACHE = ROOT / "data" / "llm_cache"
RESULTS = ROOT / "data" / "results"
SUMMARY = ROOT / "data" / "summary"
NEWS = ROOT / "data" / "news"
SIDE = {"long": 1, "short": -1, "flat": 0}

load_env_file(ROOT)
md_ = Market.from_raw(load_or_download(ROOT / "data" / "wti_daily.csv"), adjust_rolls=rules.ADJUST_ROLLS)
span = season_span(md_, START, END)
dds = decision_dates(md_, START, END)
mapping = json.load(open(NEWS / "news_shuffle.json"))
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
    print(f"days long / short / flat: {(log['held'] == 'long').sum()} / {(log['held'] == 'short').sum()} / {(log['held'] == 'flat').sum()}; "
          f"trades {len(tr)}; distinct p_up values {log['p_up'].round(2).nunique()}; final P&L {res['balance'].iloc[-1] - 10_000:+,.0f}")
    return res""")

md("""## 1. The master corpus

One row per story per day, the top 20 by `daily_rank`. The CSV stays on this machine (gitignored); the repository carries the daily counts.""")
code("""top = news.load_master(ROOT / news.MASTER_TOP)
top["trading_day"] = news.assign_trading_day(top["published_at"], md_.bars.index)
inwin = top[top["trading_day"].isin(dds)]
print(f"{len(top):,} stories in the file, {len(inwin):,} on the window's decision days, {inwin['trading_day'].nunique()} of {len(dds)} days covered")
print(f"{(inwin['source_type'] == 'gov').mean():.0%} from government sites; {(inwin['provenance'] == 'aggregator').mean():.0%} via aggregators")
ny = inwin["published_at"].dt.tz_convert(news.CUTOFF_TZ)
print(f"{((ny.dt.hour * 60 + ny.dt.minute) >= news.CUTOFF_MINUTES).mean():.0%} seen after the 14:30 New York settlement and so counted for the next trading day")
late = inwin[ny >= inwin["trading_day"].dt.tz_localize(news.CUTOFF_TZ) + pd.Timedelta(hours=14, minutes=30)]
assert late.empty, "look-ahead: a story seen after the settlement counted for its own day"
print("check passed: no story is counted for a day before it was seen\\n")
inwin["domain"].value_counts().head(10).rename("stories").to_frame().T""")
code("""inwin["topic"].value_counts().head(10).rename("stories in the window").to_frame()""")

md("""## 2. The v3 digest

The tape filter of v1 still applies: the corpus ranks a plain price report highly when it is timely, and the player already has the prices. Saved as `news_digests_v3.jsonl` (local) and `news_daily_counts_v3.csv` (published).""")
code("""digests3, counts3 = news.build_digests_v3(top, md_, START, END)
news.save_digests(digests3, counts3, NEWS, version=3)
assert set(digests3) >= {str(t.date()) for t in dds}
c1 = pd.read_csv(NEWS / "news_daily_counts.csv")
pd.DataFrame({"v1 (API feed)": c1[["n_articles", "n_price_reports", "n_shown", "digest_tokens"]].mean().round(1),
              "v3 (ranked corpus)": counts3[["n_articles", "n_price_reports", "n_shown", "digest_tokens"]].mean().round(1)}).T""")
code("""fig, ax = plt.subplots(figsize=(10, 3.2))
x = pd.to_datetime(counts3["decision_date"])
ax.bar(x, counts3["n_articles"], color="#d9d8d4", width=1.0, label="stories in the corpus")
ax.bar(x, counts3["n_shown"], color="#1baf7a", width=1.0, label="headlines shown")
ax.set_ylabel("per decision day"); ax.legend(frameon=False, loc="upper left")
ax.set_title("v3: stories per trading day, and how many reach the player", loc="left")
plt.show()""")

md("""## 3. The same day in v1 and v3

6 March 2026, two days into the March spike. The data block above the headlines is identical in both.""")
code("""d = "2026-03-06"
print("---- v1 ----"); print(news.load_digests(NEWS)[d])
print("\\n---- v3 ----"); print(digests3[d])
print(f"\\nshuffled arm shows this day the digest of {mapping[d]}")""")
code("""print("The extra paragraph in the v3 news arms' prompt:\\n"); print(news.NEWS_NOTE_V3.strip())""")

md("""## 4. One day by hand, ten days, and the projected bill""")
code("""assert os.environ.get("OPENAI_API_KEY"), "No OPENAI_API_KEY in local_settings.py"
gpt = OpenAICompatibleBackend("https://api.openai.com/v1", "OPENAI_API_KEY", reasoning_effort="low")
assert "gpt-5.1" in gpt.list_models()

def player(arm):
    return NewsLLMAgent(f"gpt-5-1_P2v3_{arm}", gpt, "gpt-5.1", prompt="P2", arm=arm, digests=digests3, mapping=mapping,
                        note=news.NEWS_NOTE_V3, cache_dir=CACHE)

t = dds[0]
payload = build_payload(md_.asof(t), Book().snapshot(float(md_.bar(t)["close"])))
a = player("real"); dcs = a.decide(payload); r = a.records[-1]
usd, p_tok, c_tok = cost([r])
print(f"{t.date()}: {p_tok} prompt tokens, {c_tok} answer tokens, ${usd:.4f}, {r.latency_s:.1f}s")
print(f"POSITION {dcs.position}   P_UP {dcs.p_up}   THESIS {dcs.thesis}\\nREASONING {dcs.reasoning}")""")
code("""look = player("real")
play(look, end=end_after(md_, 10, START), save=False)
usd, p_tok, c_tok = cost(look.records); n = len(look.records)
print(f"\\n{n} answers: {p_tok:,} prompt tokens, {c_tok:,} answer tokens, ${usd:.3f}")
print(f"PROJECTION, two arms x {span['days']} days: ≈ ${usd / n * 2 * span['days']:.0f}")""")

md("""## 5. The two arms, once each

Set `RUN_V3 = True` in the first cell. Each cell is one arm and can be rerun on its own.""")
code("""if not RUN_V3: raise SystemExit("RUN_V3 is False: read the projection, then set it to True in the first cell.")
v3 = {}
v3["real"] = play(player("real"))""")
code("""if not RUN_V3: raise SystemExit("RUN_V3 is False")
v3["shuffled"] = play(player("shuffled"))""")

md("""## 6. v1, v2 and v3, and the pre-registered rule

Everything saved so far, read back. The day-by-day test is notebook 03's: on the days where two arms want different positions, the next day's return times the difference in position, before costs.""")
code("""base = run(md_, [Flat(), BuyAndHold()], START, END)
null = random_traders_cached(md_, RESULTS, START, END)
saved = collect_saved(RESULTS)
export_summary({**saved, **base}, null, SUMMARY, {**span, "window_start": START, "window_end": END, "arms": ARMS,
                                                 "versions": ["v1", "v2 (GPT-5.1 only)", "v3 (GPT-5.1 only)"], "run_date": str(pd.Timestamp.today().date())})
S = load_summary(ROOT, "summary")
GPT = [n for n in ["gpt-5-1_P2_none", "gpt-5-1_P2_real", "gpt-5-1_P2_shuffled", "gpt-5-1_P2v2_real", "gpt-5-1_P2v2_shuffled",
                   "gpt-5-1_P2v3_real", "gpt-5-1_P2v3_shuffled"] if n in saved]
rows = []
for n in GPT:
    r = saved[n]; pm, tm, fs = pnl_metrics(r["balance"]), trade_metrics(r["trades"], r["log"]), forecast_scores(r["log"])
    rows.append({"player": LABELS[n], "return": f"{pm['total_return']:+.1%}", "beats random (in 100)": round(S.value(LABELS[n], "beats_random")),
                 "trades": tm["n_trades"], "days in cash": tm["days_flat"], "worst drop": f"{pm['max_drawdown']:.0%}",
                 "Brier skill": round(fs["brier_skill"], 3), "direction right": f"{fs['hit_rate']:.0%}"})
pd.DataFrame(rows).set_index("player")""")
code("""def compare(a_name, b_name):
    \"\"\"Arm a against arm b on the days they disagree: next-day return x (position a - position b).\"\"\"
    a, b = saved[a_name]["log"].set_index("decision_date"), saved[b_name]["log"].set_index("decision_date")
    ret = b["next_close"] / b["close"] - 1
    pa, pb = a["wanted"].map(SIDE), b["wanted"].map(SIDE)
    edge = ((pa - pb) * ret)[pa != pb]
    return {"arm": LABELS[a_name], "against": LABELS[b_name], "days differing": int(len(edge)), "better": int((edge > 0).sum()),
            "worse": int((edge < 0).sum()), "net per $10k": round(edge.sum() * 1e4),
            "t": round(edge.mean() / edge.std() * np.sqrt(len(edge)), 2) if len(edge) > 1 else np.nan}

pairs = [("gpt-5-1_P2v3_real", "gpt-5-1_P2_none"), ("gpt-5-1_P2v3_shuffled", "gpt-5-1_P2_none"),
         ("gpt-5-1_P2v3_real", "gpt-5-1_P2v3_shuffled"), ("gpt-5-1_P2v3_real", "gpt-5-1_P2_real")]
cmp = pd.DataFrame([compare(a, b) for a, b in pairs if a in saved and b in saved])
display(cmp.set_index(["arm", "against"]) if len(cmp) else "no v3 arm saved yet")
if {"gpt-5-1_P2v3_real", "gpt-5-1_P2v3_shuffled", "gpt-5-1_P2_real"} <= set(saved):
    net = {(a, b): compare(a, b)["net per $10k"] for a, b in pairs[2:]}
    x, y = net[pairs[2]] > 0, net[pairs[3]] > 0
    print(f"\\nPre-registered rule: v3 real beats v3 shuffled on the days they differ: {x}; v3 real beats v1 real: {y}  ->  v3 counts as better: {x and y}")""")
code("""V3 = [n for n in GPT if "v3" in n]
if V3: pnl_chart(S, [LABELS[n] for n in GPT if "v2" not in n] + ["Hold oil all year"], "GPT-5.1, v1 and v3 by arm: cumulative P&L, USD"); plt.show()""")
code("""if V3: luck_chart(S, [LABELS[n] for n in GPT] + ["Do nothing (cash)", "Hold oil all year"]);""")
code("""# how often the v3 arms' reasoning names the news, against v1
import re
NEWS_WORDS = re.compile(r"opec|iran|hormuz|sanction|tanker|inventor|supply|output|saudi|russia|ukrain|headline|news|strait|ceasefire|strike", re.I)
rows = []
for n in GPT:
    log = saved[n]["log"]; text = log["reasoning"].fillna("") + " " + log["thesis"].fillna("")
    rows.append({"player": LABELS[n], "answers citing the news": f"{text.map(lambda s: bool(NEWS_WORDS.search(s))).mean():.0%}",
                 "words per reasoning": int(log["reasoning"].fillna("").str.split().map(len).mean())})
pd.DataFrame(rows).set_index("player")""")

md("""## 7. What v3 found

*[To write after the run.]*""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "05_v3_ranked_news.ipynb"
nbf.write(nb, out)
print("wrote", out)
