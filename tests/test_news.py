"""Checks for the news layer: the point-in-time cutoff, de-duplication, the price-report filter,
the digest budget, the shuffled mapping, and the news player."""
import json
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from oilnews.agents import NewsLLMAgent
from oilnews.data import Market, synthetic
from oilnews.engine import Book
from oilnews.news import (MAX_HEADLINES, MAX_TOKENS, NEWS_NOTE, assign_trading_day, build_digests, dedupe, digest_text,
                          estimate_tokens, first_sentence, is_price_report, load_digests, save_digests, shuffled_mapping)
from oilnews.prompt import build_payload
from oilnews.replay import decision_dates, run

START, END = "2025-10-01", "2026-09-30"


@pytest.fixture(scope="module")
def md():
    return Market.from_raw(synthetic(n_days=1150, start="2022-06-01", seed=11))


def _articles(rows):
    df = pd.DataFrame(rows)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    df["domain_rank"] = df.get("domain_rank", pd.Series([100] * len(df)))
    df["text"] = df.get("text", pd.Series([""] * len(df)))
    return df


def test_cutoff_is_1430_new_york_and_rolls_to_the_next_trading_day(md):
    days = md.bars.index
    # a Tuesday in the window; 18:00 UTC = 14:00 New York (EDT) -> same day; 19:00 UTC = 15:00 NY -> next day
    tue = pd.Timestamp("2026-06-02")
    assert tue in days
    a = _articles([{"published_at": "2026-06-02T18:00:00Z", "title": "a", "domain": "x"},
                   {"published_at": "2026-06-02T19:00:00Z", "title": "b", "domain": "x"},
                   {"published_at": "2026-06-06T10:00:00Z", "title": "sat", "domain": "x"}])    # Saturday
    td = assign_trading_day(a["published_at"], days)
    assert td.iloc[0] == tue
    assert td.iloc[1] == md.next_date(tue)
    assert td.iloc[2] == days[days.searchsorted(pd.Timestamp("2026-06-06"))]       # the Monday after


def test_dedupe_strips_source_tags():
    a = _articles([{"published_at": "2026-01-05T10:00:00Z", "title": "OPEC+ holds output steady - The Economic Times", "domain": "a"},
                   {"published_at": "2026-01-05T11:00:00Z", "title": "OPEC+ holds output steady", "domain": "b"},
                   {"published_at": "2026-01-05T12:00:00Z", "title": "OPEC+ holds output steady, ETEnergyworld", "domain": "c"},
                   {"published_at": "2026-01-05T12:00:00Z", "title": "Something else entirely", "domain": "c"}])
    d = dedupe(a)
    assert len(d) == 2 and d.iloc[0]["domain"] == "a"      # the earliest copy survives


def test_price_report_filter():
    yes = ["Oil prices dip over 1% as Trump indicates ongoing Iran talks", "Brent Crude Slips as US-Iran Uncertainty Persists",
           "Oil prices on track for largest weekly gain in four years", "Oil Prices Soar Past $100 Amidst Tanker Attacks",
           "Oil Price Today (June 2): Crude oil at $95 per barrel", "Crude heads for weekly loss"]
    no = ["OPEC+ increases production quotas for July", "India scrambles for crude as Gulf war hits supplies",
          "Ghana set to begin refining its own crude", "Morgan Stanley raises 1Q27 Brent forecast to $100",
          "How much crude is actually flowing through Hormuz"]
    assert all(is_price_report(t) for t in yes), [t for t in yes if not is_price_report(t)]
    assert not any(is_price_report(t) for t in no), [t for t in no if is_price_report(t)]


def test_first_sentence_skips_furniture_and_keeps_abbreviations():
    text = ("Miners lift FTSE 100 while oil price heads lower\nJeremy Cutler, Alliance News Tue, 2 June 2026 at 7:22 pm GMT+3 6 min read\n"
            "A surge of U.S. crude oil is arriving in Asia, but the record volumes are nowhere near enough to offset the loss. More follows.")
    s = first_sentence(text, "Miners lift FTSE 100 while oil price heads lower")
    assert s.startswith("A surge of U.S. crude oil") and s.endswith("loss.")
    assert first_sentence("", "t") == "" and first_sentence(None, "t") == ""
    long = " ".join(["word"] * 60) + "."
    assert first_sentence(long).count(" ") == 24 and first_sentence(long).endswith("…")


def test_digest_budget_and_order():
    rows = [{"published_at": f"2026-01-05T{h:02d}:00:00Z", "title": f"Story number {i} about supply and OPEC decisions {'x' * 60}",
             "domain": f"d{i}", "domain_rank": 1000 - i, "text": "Body sentence that is long enough to count as real text here."}
            for i, h in enumerate(range(1, 14))]
    rows.append({"published_at": "2026-01-05T09:30:00Z", "title": "Oil prices fall 2%", "domain": "p", "domain_rank": 1, "text": ""})
    text, shown, dropped = digest_text(_articles(rows))
    assert dropped == 1 and 1 <= shown <= MAX_HEADLINES and estimate_tokens(text) <= MAX_TOKENS + 5
    assert "Story number 12" in text.split("\n")[1]                 # lowest domain rank (biggest outlet) first
    assert "Oil prices fall" not in text
    t0, s0, d0 = digest_text(_articles(rows)[:0])
    assert s0 == 0 and "none collected" in t0


def test_build_digests_covers_every_decision_day_and_counts_are_public(md, tmp_path):
    dds = decision_dates(md, START, END)
    rows = [{"published_at": (t - pd.Timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ"), "title": f"Supply story {i}", "domain": "n",
             "text": "An OPEC delegate said output would be unchanged for the quarter ahead."} for i, t in enumerate(dds[::3])]
    dig, counts = build_digests(_articles(rows), md, START, END)
    assert set(dig) == {str(t.date()) for t in dds} and len(counts) == len(dds)
    assert (counts["n_shown"] > 0).sum() == len(dds[::3])
    m = shuffled_mapping(list(dig))
    save_digests(dig, counts, tmp_path, m)
    assert load_digests(tmp_path) == dig
    public = pd.read_csv(tmp_path / "news_daily_counts.csv")
    assert "digest" not in public.columns and "title" not in public.columns
    assert set(json.load(open(tmp_path / "news_shuffle.json"))) == set(dig)


def test_shuffled_mapping_is_a_derangement_and_reproducible():
    days = [f"d{i}" for i in range(50)]
    m1, m2 = shuffled_mapping(days, seed=7), shuffled_mapping(days, seed=7)
    assert m1 == m2 and all(k != v for k, v in m1.items()) and sorted(m1.values()) == sorted(days)
    assert shuffled_mapping(days, seed=8) != m1


class _Echo:
    """A backend that records the prompt it was sent and answers flat."""
    name = "echo"; signature = {}

    def __init__(self): self.seen = []

    def complete(self, system, user, model, temperature, schema, seed=None, max_tokens=900):
        self.seen.append((system, user))
        return SimpleNamespace(text=json.dumps({"reasoning": "r", "p_up": 0.5, "position": "flat", "thesis": "t"}),
                               prompt_tokens=1, completion_tokens=1, latency_s=0.0)


def test_news_player_arms(md):
    dds = decision_dates(md, START, END)
    dig = {str(t.date()): f"HEADLINES: digest for {t.date()}" for t in dds}
    m = shuffled_mapping(list(dig))
    t = dds[5]
    payload = build_payload(md.asof(t), Book().snapshot(float(md.bar(t)["close"])))
    out = {}
    for arm in ("none", "real", "shuffled"):
        be = _Echo()
        a = NewsLLMAgent(f"x_{arm}", be, "m", prompt="P2", arm=arm, digests=dig, mapping=m, cache_dir=tempfile.mkdtemp())
        a.decide(payload)
        out[arm] = be.seen[0]
    sysn, usern = out["none"]; sysr, userr = out["real"]; syss, users = out["shuffled"]
    assert NEWS_NOTE not in sysn and "HEADLINES" not in usern                    # the none arm is the trilogy's player
    assert sysr == sysn + NEWS_NOTE == syss
    assert userr.endswith(dig[str(t.date())]) and users.endswith(dig[m[str(t.date())]]) and userr != users
    assert usern == userr[: len(usern)]                                           # the data block is identical
    with pytest.raises(ValueError):
        NewsLLMAgent("y", _Echo(), "m", prompt="P2", arm="real", cache_dir=tempfile.mkdtemp())
    with pytest.raises(ValueError):
        NewsLLMAgent("y", _Echo(), "m", prompt="P2", arm="odd", digests=dig, cache_dir=tempfile.mkdtemp())


def test_news_player_runs_a_season_and_caches_per_arm(md):
    dds = decision_dates(md, START, END)
    dig = {str(t.date()): f"HEADLINES: digest for {t.date()}" for t in dds}
    m = shuffled_mapping(list(dig))
    cache = tempfile.mkdtemp()
    be = _Echo()
    agents = [NewsLLMAgent(f"e_{arm}", be, "m", prompt="P2", arm=arm, digests=dig, mapping=m, cache_dir=cache)
              for arm in ("none", "real", "shuffled")]
    res = run(md, agents, START, END)
    assert all(len(r["log"]) == len(dds) for r in res.values())
    assert len(be.seen) == 3 * len(dds)                                            # three arms, three sets of answers
    be2 = _Echo()
    again = NewsLLMAgent("e_real", be2, "m", prompt="P2", arm="real", digests=dig, mapping=m, cache_dir=cache)
    run(md, [again], START, END)
    assert be2.seen == []                                                          # the second run came from the cache


# ---- v2: half positions, the bigger digest with memory, the sized player ------------------------------
def _bar(o, h, l, c):
    return pd.Series({"open": o, "high": h, "low": l, "close": c})


def test_half_positions_size_fees_stop_and_resize():
    from oilnews.engine import Book
    from oilnews.schema import Decision
    from oilnews.rules import FEE_RATE
    b = Book()
    b.step(Decision("half_long", 0.6), 100.0, "2026-01-05", _bar(100, 101, 99, 100), atr=2.0)
    assert b.position == "half_long" and b.size == 0.5
    assert b.qty * 100 == pytest.approx(5000 / (1 + FEE_RATE))                      # half the account
    assert b.stop == pytest.approx(100 - 6.0)                                       # the same 3-ATR stop from the fill
    fees_before = b.fees_paid
    b.step(Decision("long", 0.6), 100.0, "2026-01-06", _bar(100, 101, 99, 100), atr=2.0)   # half -> full: one fill on the added half
    assert b.position == "long" and b.size == 1.0 and b.stop == pytest.approx(94.0) and b.entry_price == 100.0
    assert b.fees_paid - fees_before == pytest.approx(0.5 * 10_000 * FEE_RATE, rel=0.01)
    assert len(b.trades) == 0                                                       # still the same open trade
    b.step(Decision("half_long", 0.6), 100.0, "2026-01-07", _bar(100, 101, 99, 100), atr=2.0)   # full -> half
    assert b.size == 0.5 and len(b.trades) == 0
    b.step(Decision("half_short", 0.4), 100.0, "2026-01-08", _bar(100, 101, 99, 100), atr=2.0)   # flip: close, then open half short
    assert len(b.trades) == 1 and b.position == "half_short" and b.stop == pytest.approx(106.0)
    t = b.trades[0]
    assert t.fees == pytest.approx(FEE_RATE * (5000 + 5000 + 5000 + 5000) / (1 + FEE_RATE), rel=0.02)   # open, add, trim, close
    assert t.pnl == pytest.approx(-t.fees, abs=0.5)                                 # flat prices: the trade lost its fees


def test_v1_players_are_untouched_by_v2():
    from oilnews.prompt import OUTPUT_CONTRACT, MANDATE_P2, MANDATE_P2_SIZED, render_text
    from oilnews.schema import json_schema
    assert "half" not in OUTPUT_CONTRACT and "half" not in MANDATE_P2
    assert json_schema()["properties"]["position"]["enum"] == ["long", "short", "flat"]
    assert set(json_schema(sizes=True)["properties"]["position"]["enum"]) == {"long", "short", "flat", "half_long", "half_short"}
    assert "half long (half of it)" in MANDATE_P2_SIZED
    assert render_text({"a": 1}).endswith(OUTPUT_CONTRACT) and "half_long" in render_text({"a": 1}, sizes=True)


def test_sized_news_player(md):
    dds = decision_dates(md, START, END)
    dig = {str(t.date()): f"HEADLINES: digest for {t.date()}" for t in dds}
    be = _Echo()
    a = NewsLLMAgent("v2", be, "m", prompt="P2", arm="real", digests=dig, cache_dir=tempfile.mkdtemp(), sizes=True)
    t = dds[3]
    a.decide(build_payload(md.asof(t), Book().snapshot(float(md.bar(t)["close"]))))
    system, user = be.seen[0]
    assert "half long (half of it)" in system and system.endswith(NEWS_NOTE) and '"half_short"' in user
    with pytest.raises(ValueError):
        NewsLLMAgent("v2", _Echo(), "m", prompt="P3", arm="none", cache_dir=tempfile.mkdtemp(), sizes=True)


def test_v2_digest_has_memory_of_past_days_only(md, tmp_path):
    from oilnews.news import V2_MAX_TOKENS, V2_MEMORY_DAYS
    dds = decision_dates(md, START, END)
    rows = []
    for i, t in enumerate(dds[:40]):
        for j in range(4):
            rows.append({"published_at": (t - pd.Timedelta(hours=3 + j)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "title": f"Supply story {i}-{j}", "domain": "cnbc.com" if j == 0 else "n",
                         "text": "An OPEC delegate said output would be unchanged for the quarter ahead."})
    a = _articles(rows)
    dig1, c1 = build_digests(a, md, START, END, version=1)
    dig2, c2 = build_digests(a, md, START, END, version=2)
    d = str(dds[10].date())
    assert "EARLIER THIS WEEK" in dig2[d] and "EARLIER THIS WEEK" not in dig1[d]
    assert "(cnbc.com)" in dig2[d].split("\n")[1]                                    # best source first in v2
    mem = dig2[d].split("EARLIER THIS WEEK")[1]
    for i in range(5, 10):                                                           # the five previous days are there
        assert f"Supply story {i}-0" in mem
    assert "Supply story 10-" not in mem and "Supply story 11-" not in mem           # not today, not the future
    assert c2["digest_tokens"].max() <= V2_MAX_TOKENS + 400                          # today's block plus the memory
    save_digests(dig2, c2, tmp_path, version=2)
    assert load_digests(tmp_path, version=2) == dig2 and (tmp_path / "news_daily_counts_v2.csv").exists()


# ---- v3: the ranked master corpus ---------------------------------------------------------------------
def test_v3_digest_follows_daily_rank_after_the_cutoff_and_the_tape_filter(md, tmp_path):
    from oilnews.news import NEWS_NOTE_V3, V3_MAX_HEADLINES, V3_MAX_TOKENS, build_digests_v3, load_master
    dds = decision_dates(md, START, END)
    t = dds[10]
    rows = []
    for i, dr in enumerate(range(1, 16)):                      # 15 ranked stories seen before the close
        rows.append({"day": str(t.date()), "daily_rank": dr, "rank_score": 1 - dr / 20, "source_type": "press",
                     "provenance": "publisher", "domain": "site%d.com" % dr, "domain_rank": 1000 - dr,
                     "title": "Oil prices rise 2% on Hormuz fears" if dr == 1 else f"Ranked story {dr} on Hormuz shipping",
                     "published_utc": (t + pd.Timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "seen_utc": (t + pd.Timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "story_id": f"s{dr}", "story_n_domains": 1, "topic": "x", "driver": "y",
                     "text": "Tankers were diverted from the strait on Tuesday after a drone attack, the operator said."})
    # seen after the close, counts for the next day, however high its rank
    rows.append({**rows[1], "daily_rank": 0, "title": "Late story seen after settlement", "story_id": "late",
                 "seen_utc": (t + pd.Timedelta(hours=20)).strftime("%Y-%m-%dT%H:%M:%SZ")})
    rows.append({**rows[1], "title": "Video", "domain": "youtube.com", "story_id": "yt"})
    path = tmp_path / "top.csv"; pd.DataFrame(rows).to_csv(path, index=False)
    top = load_master(path)
    assert "youtube.com" not in set(top["domain"])
    dig, counts = build_digests_v3(top, md, START, END)
    d = dig[str(t.date())]; lines = d.split("\n")[1:]
    assert "Late story" not in d and "Late story" in dig[str(dds[11].date())]
    assert "Oil prices rise" not in d                                               # tape report set aside
    assert lines[0].startswith("- Ranked story 2") and lines[1].startswith("- Ranked story 3")
    assert len(lines) <= V3_MAX_HEADLINES and estimate_tokens(d) <= V3_MAX_TOKENS
    assert "Tankers were diverted" in lines[0]
    c = counts.set_index("decision_date").loc[str(t.date())]
    assert c["n_articles"] == 15 and c["n_price_reports"] == 1 and c["n_shown"] == len(lines)
    save_digests(dig, counts, tmp_path, version=3)
    assert load_digests(tmp_path, version=3) == dig and (tmp_path / "news_daily_counts_v3.csv").exists()
    a = NewsLLMAgent("v3", SimpleNamespace(name="echo"), "m", prompt="P2", arm="real", digests=dig, note=NEWS_NOTE_V3,
                     cache_dir=tempfile.mkdtemp())
    assert a.system.endswith(NEWS_NOTE_V3) and NEWS_NOTE not in a.system


# ---- the judge and the walk-forward model (notebook 07) ------------------------------------------------
def test_judge_parses_scores_and_hides_the_header():
    from oilnews.judge import parse_scores, _strip_header
    d = parse_scores('{"supply": 2, "demand": -1, "surprise": 1, "net": 1, "note": "attack on pipeline"}')
    assert d["valid"] and d["supply"] == 2 and d["net"] == 1
    assert parse_scores('{"supply": 7, "demand": 0, "surprise": 0, "net": -5, "note": ""}')["supply"] == 2
    assert not parse_scores("nonsense")["valid"]
    dig = "HEADLINES (published before today's close; 9 collected, 3 set aside):\n- A story (x.com) Something.\n- B story (y.com)"
    assert _strip_header(dig).startswith("- A story") and "collected" not in _strip_header(dig)
    assert "No oil-related headlines" in _strip_header("HEADLINES: none collected today.")


def test_walk_forward_is_out_of_sample_and_finds_a_planted_signal(md):
    from oilnews.forecast import build_table, walk_forward, score, run_all, shuffle_test, NEWS_FEATURES
    dds = decision_dates(md, START, END)
    rng = np.random.default_rng(0)
    # a planted signal: net = sign of tomorrow's move, right 70% of the time; everything else noise
    tgt = pd.Series([float(md.bars["close"].iloc[md.bars.index.get_loc(t) + 1] > md.bars.loc[t, "close"]) for t in dds],
                    index=[str(t.date()) for t in dds])
    net = np.where(rng.random(len(tgt)) < 0.7, np.where(tgt == 1, 1.0, -1.0), np.where(tgt == 1, -1.0, 1.0))
    scores = pd.DataFrame({"supply": rng.integers(-2, 3, len(tgt)), "demand": rng.integers(-2, 3, len(tgt)),
                           "surprise": rng.integers(0, 3, len(tgt)), "net": net}, index=tgt.index)
    tab = build_table(md, dds, scores)
    assert list(tab.columns[:3]) == ["ret_5d", "ret_20d", "rsi14"] and tab["up_1"].notna().all()
    p = walk_forward(tab, ["net"], horizon=1, min_train=60)
    assert p.iloc[:60].isna().all() and p.iloc[60:].notna().all()
    s = score(p, tab, 1)
    assert s["hit_rate"] > 0.6 and s["brier_skill"] > 0                      # the planted signal is found
    res, _ = run_all(tab, horizons=(1,), min_train=60)
    assert res.loc[("news", 1), "hit_rate"] > res.loc[("prices", 1), "hit_rate"]
    real, null = shuffle_test(tab, ["net"], horizon=1, n=20, min_train=60)
    assert real > null.max()                                               # shuffling the scores destroys it
    # at horizon 5 the last four decision days have no outcome inside the market data? (synthetic runs on, so they do)
    assert tab["fwd_5"].notna().sum() >= len(tab) - 4
