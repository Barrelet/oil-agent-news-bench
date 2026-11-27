# oil-agent-news-bench

Does news help an AI trade oil? The [oil-agent-bench](https://github.com/Barrelet/oil-agent-bench) game, played again with the day's oil headlines added to the data. Same rules, same costs, same disaster stop, same prompts; the game code is copied here so this repository stands on its own.

**Design, fixed on 22 November 2026 before any run.** Window: 1 December 2025 to 30 September 2026 (the trilogy's test year minus its first two months, which the article collection does not cover). Players: GPT-5.1 with Prompt 2 and Qwen3 8B with Prompt 3, each model's best prompt in the trilogy. Three arms per player on the same days: `none` (the trilogy's player, unchanged), `real` (the day's own headlines), `shuffled` (another day's headlines, by a fixed mapping). If `real` beats `none` but not `shuffled`, the model reacts to the presence of text, not to its content. Scored first on the forecast (the stated chance that oil closes higher), then on P&L.

**The news.** One year of oil-related articles with publication timestamps, turned into one digest per trading day by rules in `oilnews/news.py`: a 14:30 New York cutoff (the WTI settlement), one copy of each story, headlines that only report the day's price move set aside, at most 10 headlines with the first sentence of each article, about 450 tokens. Nothing is summarised or written by another model. The article text stays local; the repository carries the code, the daily counts (`data/news/news_daily_counts.csv`), the shuffle mapping and the players' answers.

**v2 (22 November 2026, pre-registered before its run).** v1 showed the headlines changing what GPT-5.1 did without improving its forecasts. v2 changes four things at once for GPT-5.1 only: half positions (five choices instead of three), a memory of the previous five days' top headlines, a bigger digest ordered by a fixed list of source quality, and `reasoning_effort="medium"`. The success rule, written before the run: v2's real-news arm beats v1's and beats its own shuffled arm. One run per arm; it cannot separate the four changes and is tested on the year it was designed after.

**What it found (26 November 2026).** Headlines changed the models' decisions on a quarter to a third of the days, and another day's headlines changed as many. The forecast, the stated chance of a rise, did not improve in any arm of either model, nor with more context (v2), nor with a curated feed (v3). The P&L differences between arms sit inside the spread between runs of the same arm: the same GPT-5.1 player spans 27 points across three seeds without news and 64 with it (notebook 06). Asked to read rather than trade, GPT-5.1 scores the day's headlines consistently and the score tracks the move of that day (correlation +0.31) and of the previous week (+0.44), not the next day (+0.01): by the close the news is in the price (notebook 07). The story in three charts: `notebooks/news_story.ipynb`.

Not investment advice.

## Notebooks

| Notebook | What it does | Time |
|---|---|---|
| `news_story.ipynb` | **Start here.** The three posts' charts and numbers from the saved runs, no model calls | seconds |
| `news_story_full.ipynb` | The same three posts with the news work shown: stories per day and what they were about, the reader's four tags per day, the bullish/neutral/bearish bins on the price, the most bullish and bearish days | about 1 min |
| `01_news_data.ipynb` | The articles, the cutoff, the price-report filter, one digest per day, what a player reads. No model calls | about 1 min |
| `02_runs.ipynb` | The three arms for each player, one cell per run; a ten-day look with the projected cost before GPT-5.1's full runs; baselines, random traders and the summary | GPT-5.1 about 1 h, about $4; Qwen about 1 h per arm |
| `04_v2_runs.ipynb` | v2, pre-registered: half positions, a five-day news memory, a bigger digest ordered by source quality, medium reasoning; GPT-5.1 only, three arms once, compared with v1 | about 1.5 h, about $15 to $30 |
| `05_v3_ranked_news.ipynb` | v3: the v1 player on a separately built, story-grouped corpus ranked by relevance and timeliness (`data/master-news-data/`, CSVs local only); real and shuffled arms once, compared with v1 and v2. Caveat stated in the notebook: the ranking uses model scores written after the test year | about 20 min, about $4 |
| `06_seeds.ipynb` | Two more seeds (8, 9) of the v3 news arm and the no-news arm. Pre-registered rule: news beats no news on the day-by-day test in all three seed pairs | about 1.5 h, about $5 |
| `07_judge_model.ipynb` | The language model as reader, not trader: GPT-5.1 scores each day's digest on four fixed scales (three seeds, averaged), a ridge logistic regression fit walk-forward forecasts the 1- and 5-day direction from prices, news, or both, scored out of sample against 500 shuffles of the news scores | about 15 min, about $1 |
| `03_results.ipynb` | What changed with the news: forecasts, decisions day by day against the no-news arm, the shuffled control, the kind of trader each model became, what the reasoning shows. No model calls | seconds |

## Running it

```bash
pip install -e ".[dev]"
pytest                             # 44 checks
```

`local_settings.py` (gitignored; see `local_settings.example.py`) holds `ARTICLES_PATH`, the path to the article file, and `OPENAI_API_KEY` for GPT-5.1. Notebook runs that call a model need Ollama with `qwen3:8b` pulled, or the OpenAI key.

## Disclaimer

This is a research experiment on a paper account. All results are simulated on historical prices and are hypothetical: no money was traded, and nothing here is investment advice, a recommendation, or an offer to trade any instrument. Past or simulated performance says nothing about future results. The code and data are provided as they are, without warranty of any kind.

Prices come from Yahoo Finance under its terms of use and are not redistributed in this repository. Articles were collected through a commercial news API under its terms; their text is not redistributed. GPT-5.1 is accessed through OpenAI's API under OpenAI's terms. Qwen3 is released by Alibaba Cloud under the Apache-2.0 licence. This project is independent of and not endorsed by OpenAI or Alibaba. Product and model names are the trademarks of their owners.

Code in this repository: MIT licence, see `LICENSE`.
