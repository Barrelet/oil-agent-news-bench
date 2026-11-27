# master-news-data

Master oil-news corpus, copied on 24 Nov 2026 from `Documents/Trading/oil-news-master`. To refresh it, rebuild there with `python build_master.py` and copy the two CSV files again.

One table of oil news from both Webz.io pulls, scored by the same LLM, ranked within each day by
relevance and timeliness. Use it as the shared input for news experiments.


## Sources

| Pull | Folder | Articles | Window |
|---|---|---|---|
| Press (keyword oil queries) | `sentiment-oil` | 5,165 | 30 Nov 2025 to 13 Nov 2026 |
| Government (`trust.source.type:gov_news`, oil headline terms) | `news-provenance-oil` | 2,075 | 25 Nov 2025 to 13 Nov 2026 |

7,240 articles, 6,697 stories, 4,803 about crude markets.

## Files

- `master-news-data_all_articles.csv`: every article, sorted by day then `daily_rank`.
- `master-news-data_daily_top.csv`: one article per story (the best-ranked one), oil-relevant only, top 20 per day. Median 14 stories a day. Start here for most experiments.

## How articles are ranked

1. **Stories.** Headlines that are near-duplicates (TF-IDF cosine at least 0.55) and appear within 48 hours of each other form one story (`story_id`). This catches syndicated copies (Reuters on Yahoo, AOL, Indiatimes), not different stories about the same event.
2. **Article relevance (0 to 1)**, zero unless the LLM marked the article as about crude markets (`r = 1`) and it is not junk:
   - 35% news type: supply disruption, sanctions and geopolitics, OPEC policy = 1, inventories 0.8, demand and macro 0.7, price recap 0.3, other 0.2
   - 30% signal strength: |s| x c, full marks at 0.6
   - 15% source quality: government's own announcement 1, publishers by Webz domain rank, aggregators 0.5, state media rewriting news 0.4
   - 20% breadth: number of distinct sites carrying the story
3. **Relevance** = the best article relevance within the story, so every copy shares the story's importance.
4. **Timeliness (0 to 1)**: 1 for the first report of a story, halving every 6 hours after that. Halved again for price recaps ("Brent rose 2%..."), which describe moves that already happened.
5. **Rank score** = relevance x (0.4 + 0.6 x timeliness). `daily_rank` orders articles within each `day` (UTC date of publication).

## Columns

| Column | Meaning |
|---|---|
| `day`, `daily_rank`, `rank_score`, `relevance`, `timeliness` | Ranking (see above) |
| `article_relevance`, `junk` | The article's own relevance, and a flag for price-page and prediction-market spam |
| `article_id` | `P<id>` press (matches `id` in `sentiment-oil`), `G<uuid prefix>` government |
| `source_type`, `provenance` | press or gov, and publisher / aggregator / gov_own_announcement / gov_reporting |
| `domain`, `domain_rank`, `source_quality` | Site, Webz rank (lower = bigger), quality weight |
| `published_utc`, `seen_utc`, `seen_day` | Publication time and when the article became available. For government items `seen_utc` is Webz's crawl time (median 4 hours later, see `gov_crawl_delay_h`). Press has no crawl time, so `seen_utc` = `published_utc` |
| `story_id`, `story_size`, `story_n_domains`, `story_first_seen_utc`, `hours_after_first`, `is_story_first`, `is_story_best` | Story grouping |
| `scored`, `r`, `s`, `c`, `driver`, `p` | LLM scores: about crude, Brent direction -1 to 1, confidence, driver, government's own announcement (gov only) |
| `topic`, `topic_core` | Topic cluster (press only) |
| `u`, `us`, `ud`, `f` | Uncertainty scores (press only) |
| `url`, `text` | Link and first 800 characters |

## Use

```python
import pandas as pd
top = pd.read_csv("data/master-news-data/master-news-data_daily_top.csv", parse_dates=["published_utc", "seen_utc"])
daily = top[top.daily_rank <= 5].groupby("day").s.mean()      # sentiment of the day's top 5 stories
```

## Caveats

- **Timing for price tests.** Use `seen_utc` for anything that claims a lead. Press timestamps are publication times, so they slightly flatter press timeliness compared with government items.
- **Coverage.** Webz returns few articles before December 2025, and the press corpus leans heavily on Indiatimes, Yahoo and Moneycontrol.
- **Unscored articles.** 140 articles have no LLM score (120 government). Re-running `news-provenance-oil/03_score_gov.py` retries them, then rebuild.
- **The weights are judgement, not fitted.** They are set by hand so they cannot overfit price data. Change them at the top of `oil-news-master/build_master.py`.
