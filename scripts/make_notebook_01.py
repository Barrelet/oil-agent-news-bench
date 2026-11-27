"""Generates notebooks/01_news_data.ipynb: the news layer, no model calls.

    python scripts/make_notebook_01.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))        # noqa: E731

md("""# 01 — The news the players will see

The three posts of October 2026 ([oil-agent-bench](https://github.com/Barrelet/oil-agent-bench)) gave AI models a year of WTI prices and nothing else. No player could call the next day better than a coin. The obvious objection: a trader has the news. This experiment gives the same players the day's oil headlines and asks whether anything changes.

**The design, fixed before any run (22 November 2026):**
- Same game, same rules, same costs, same disaster stop as the trilogy; the code is copied here so this repository stands on its own.
- Window: **1 December 2025 to 30 September 2026**, the trilogy's test year minus its first two months, which the article collection does not cover.
- Players: **GPT-5.1 with Prompt 2** and **Qwen3 8B with Prompt 3**, each model's best prompt in the trilogy. Adding news to a losing prompt would tell us nothing.
- **Three arms per player**, same days, same data: `none` (the trilogy's player, unchanged), `real` (the day's own headlines), `shuffled` (another day's headlines, by a fixed mapping). If `real` beats `none` but not `shuffled`, the model is reacting to the presence of text, not to its content.
- Scored first on the **forecast** (does the stated chance of a rise improve?), then on P&L.

**The news.** One year of oil-related articles collected through a news API, with publication timestamps. This notebook turns them into one short digest per trading day under rules written down in `oilnews/news.py`:
1. **Point in time.** WTI settles at 14:30 New York. An article published before that belongs to that day; anything later, and anything on a weekend or holiday, rolls to the next trading day.
2. **One copy of each story.** Syndicated duplicates are dropped after stripping source tags; video sites are excluded.
3. **No tape reports.** A headline that only reports the day's price move ("Oil prices dip 1% as…") is set aside: the player already has the prices. The rule is a fixed word list, printed below.
4. **At most 10 headlines**, biggest outlets first, each with the first sentence of the article cut at 25 words, within about 450 tokens. Nothing is summarised, scored or written by another model: a summariser trained after 2026 would know how the year ended.
5. **The shuffled arm** reuses the same digests on other days: a seeded reassignment in which no day keeps its own.

The article text stays on this machine. The repository carries the code, the daily counts and the players' answers.""")

code("""import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from oilnews import rules
from oilnews.data import Market, load_or_download
from oilnews.engine import Book
from oilnews.prompt import build_payload, render_text, estimate_tokens as data_tokens
from oilnews.replay import decision_dates, season_span
from oilnews import news
from oilnews.backends import load_env_file

START, END = "2025-12-01", "2026-09-30"
load_env_file(ROOT)                                   # local_settings.py: ARTICLES_PATH (and the API key, later)
import os
ARTICLES = os.environ.get("ARTICLES_PATH")
assert ARTICLES and Path(ARTICLES).exists(), "put ARTICLES_PATH = \\"/path/to/articles.csv\\" in local_settings.py"

md_ = Market.from_raw(load_or_download(ROOT / "data" / "wti_daily.csv"), adjust_rolls=rules.ADJUST_ROLLS)
span = season_span(md_, START, END)
dds = decision_dates(md_, START, END)
print(f"{span['days']} decisions; first trade at the open of {span['first_fill']}, last mark at the close of {span['last_mark']}")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})""")

md("""## 1. The articles""")
code("""a = news.load_articles(ARTICLES)
d = news.dedupe(a)
d["trading_day"] = news.assign_trading_day(d["published_at"], md_.bars.index)
inwin = d[d["trading_day"].isin(dds)]
print(f"{len(a):,} articles in the file, {len(d):,} distinct stories, {len(inwin):,} inside the window")
print(f"published {a['published_at'].min().date()} to {a['published_at'].max().date()}; "
      f"{(a['published_at'].dt.tz_convert(news.CUTOFF_TZ).dt.hour * 60 + a['published_at'].dt.tz_convert(news.CUTOFF_TZ).dt.minute >= news.CUTOFF_MINUTES).mean():.0%} published after the 14:30 New York settlement and so counted for the next trading day")
inwin["domain"].value_counts().head(10).rename("articles").to_frame().T""")

md("""## 2. The point-in-time cutoff, on two examples""")
code("""ex = inwin.sort_values("published_at").iloc[[0, 1]]
for r in inwin.sample(2, random_state=3).itertuples():
    ny = r.published_at.tz_convert(news.CUTOFF_TZ)
    print(f"published {ny:%a %d %b %Y %H:%M} New York  ->  counts for the decision of {r.trading_day.date()}  ({r.title[:70]})")
# the check: no article shown on a day was published after that day's 14:30 New York
late = inwin[inwin["published_at"].dt.tz_convert(news.CUTOFF_TZ) >= inwin["trading_day"].dt.tz_localize(news.CUTOFF_TZ) + pd.Timedelta(hours=14, minutes=30)]
assert late.empty, "look-ahead: an article after the settlement counted for its own day"
print("\\ncheck passed: no article is counted for a day before it was published")""")

md("""## 3. Tape reports, set aside

The word rule, so that anyone can judge it: a headline is a *price report* when the commodity and a price move appear together ("Oil prices dip…", "Brent slips", "Crude heads for weekly loss", "Oil price today"). Everything else stays.""")
code("""inwin["price_report"] = inwin["title"].map(news.is_price_report)
print(f"{inwin['price_report'].mean():.0%} of the stories in the window are price reports and are set aside\\n")
rs = np.random.default_rng(1)
print("SET ASIDE (sample):")
for t in rs.choice(inwin.loc[inwin.price_report, "title"].to_numpy(), 6, replace=False): print("  ", t)
print("\\nKEPT (sample):")
for t in rs.choice(inwin.loc[~inwin.price_report, "title"].to_numpy(), 6, replace=False): print("  ", t)""")

md("""## 4. One digest per trading day""")
code("""digests, counts = news.build_digests(a, md_, START, END)
mapping = news.shuffled_mapping(list(digests))
assert all(k != v for k, v in mapping.items()) and len(set(mapping.values())) == len(mapping)
OUT = ROOT / "data" / "news"
news.save_digests(digests, counts, OUT, mapping)
print("written:", sorted(p.name for p in OUT.iterdir()), "(the digests file is local only; the counts and the shuffle mapping are published)")
counts[["n_articles", "n_price_reports", "n_shown", "digest_tokens"]].describe().round(1).loc[["mean", "50%", "min", "max"]]""")
code("""fig, ax = plt.subplots(figsize=(10, 3.2))
x = pd.to_datetime(counts["decision_date"])
ax.bar(x, counts["n_articles"], color="#d9d8d4", width=1.0, label="stories collected")
ax.bar(x, counts["n_shown"], color="#1baf7a", width=1.0, label="headlines shown")
ax.set_ylabel("per decision day"); ax.legend(frameon=False, loc="upper left")
ax.set_title("Stories per trading day, and how many reach the player", loc="left")
plt.show()""")

md("""## 5. What a player reads on one day

The day's data block is exactly the trilogy's. The headline block is appended under it. 6 March 2026, two days into the March spike:""")
code("""t = pd.Timestamp("2026-03-06")
payload = build_payload(md_.asof(t), Book().snapshot(float(md_.bar(t)["close"])))
data_block = render_text(payload)
print(data_block[:400] + "\\n   ... (" + f"{data_tokens(data_block)} tokens of prices and statistics) ...\\n")
print(digests[str(t.date())])
print(f"\\nheadline block: about {news.estimate_tokens(digests[str(t.date())])} tokens; shuffled arm shows this day the digest of {mapping[str(t.date())]}")""")

md("""## 6. The extra paragraph in the news arms' prompt""")
code("""print(news.NEWS_NOTE.strip())""")

md("""Next: `02_runs.ipynb`, the three arms for each player.""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "01_news_data.ipynb"
nbf.write(nb, out)
print("wrote", out)
