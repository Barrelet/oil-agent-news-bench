"""The news layer: from an article file to one short headline digest per trading day.

Point-in-time rule (fixed 22 Nov 2026, before any run):
  * An article belongs to the trading day on whose close the player could have read it.
    WTI settles at 14:30 New York time, so an article published before 14:30 New York on a
    trading day belongs to that day; anything later, and anything on a weekend or holiday,
    rolls to the next trading day.
  * Duplicate titles (the same story syndicated to several sites) are kept once, the earliest.
    Video sites (EXCLUDED_DOMAINS) are dropped: their titles are not headlines.
  * Headlines that only report the day's price move ("Oil prices dip 1% as...") are set aside
    (is_price_report, a fixed word list): the player already has the prices.
  * The digest shows at most MAX_HEADLINES of the rest, biggest outlets first (lower Webz domain
    rank = bigger outlet), then earliest first, each with the first sentence of the article cut
    at FIRST_SENTENCE_WORDS words, within a budget of about MAX_TOKENS tokens. Nothing is
    summarised, scored or written by another model.
  * The shuffled arm shows the same digests on the wrong days: a seeded derangement of the
    trading days, so every digest is used exactly once and never on its own day.

Article text never leaves the local machine. The repository carries the code, the daily counts
(`news_daily_counts.csv`) and the players' answers, not the headlines.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Market
from .replay import decision_dates

CUTOFF_TZ = "America/New_York"
CUTOFF_MINUTES = 14 * 60 + 30          # 14:30 New York, the WTI settlement
MAX_HEADLINES = 10
MAX_TOKENS = 450                       # prose tokens, about 4 characters each
FIRST_SENTENCE_WORDS = 25              # the first sentence of the article, cut mechanically
SHUFFLE_SEED = 7
V3_MAX_HEADLINES = 12                  # v3 (24 Nov 2026): the ranked master corpus, top stories by daily rank
V3_MAX_TOKENS = 900
MASTER_TOP = "data/master-news-data/master-news-data_daily_top.csv"
EXCLUDED_DOMAINS = ("youtube.com",)    # video titles, not headlines (decision of 22 Nov 2026)

# v2 (22 Nov 2026): a bigger digest, ordered by source quality rather than by site size, plus a memory
# of the previous five trading days. Source order: a short fixed list, wire-like and specialist
# outlets first; anything not listed comes after, ordered by the site's size rank as before.
SOURCE_QUALITY = ("reuters.com", "bloomberg.com", "wsj.com", "ft.com", "cnbc.com", "oilprice.com", "argusmedia.com",
                  "spglobal.com", "aljazeera.com", "investing.com", "marketwatch.com", "barrons.com", "theguardian.com",
                  "bbc.com", "businessinsider.com", "tradingview.com", "yahoo.com", "aol.com")
V2_MAX_HEADLINES = 12
V2_MAX_TOKENS = 900
V2_MEMORY_DAYS = 5
V2_MEMORY_PER_DAY = 3


def source_order(domain: str) -> int:
    return SOURCE_QUALITY.index(domain) if domain in SOURCE_QUALITY else len(SOURCE_QUALITY)


def estimate_tokens(text: str) -> int:
    """Prose estimate; the JSON data block uses prompt.estimate_tokens (denser)."""
    return int(len(text) / 4)

NEWS_NOTE = ("\n\nHEADLINES. Each day you are also shown up to ten of the day's oil-related news headlines published "
             "before the close, biggest outlets first, each with the first sentence of its article. Headlines that only "
             "report the day's price move are left out. They come from general news sites and may be stale, repetitive "
             "or wrong. Use them as you see fit; nothing obliges you to act on them.")

NEWS_NOTE_V3 = ("\n\nHEADLINES. Each day you are also shown up to twelve of the day's oil-related news stories published "
                "before the close, one per story, the most relevant to the crude market first, each with the first "
                "sentence of its article. Headlines that only report the day's price move are left out. They come from "
                "general news and government sites and may be stale, repetitive or wrong. Use them as you see fit; "
                "nothing obliges you to act on them.")


def load_master(path: str | Path = MASTER_TOP) -> pd.DataFrame:
    """The ranked master corpus (one row per story per day, top 20 by daily_rank). Timing is taken from
    `seen_utc`, the moment the collector saw the article, which is the honest time for anything that claims a lead."""
    t = pd.read_csv(path, low_memory=False)
    t["published_at"] = pd.to_datetime(t["seen_utc"], utc=True, format="mixed")
    t = t[~t["domain"].isin(EXCLUDED_DOMAINS)].copy()
    t["title"] = t["title"].fillna("").astype(str).str.strip()
    t["text"] = t["text"].fillna("").astype(str)
    return t[["day", "daily_rank", "rank_score", "source_type", "provenance", "domain", "domain_rank", "title", "text",
              "published_at", "story_id", "story_n_domains", "topic", "driver"]].reset_index(drop=True)


def load_articles(path: str | Path) -> pd.DataFrame:
    """The article file: needs published_at, title, domain; domain_rank and article_id if present."""
    a = pd.read_csv(path, low_memory=False)
    need = {"published_at", "title", "domain"}
    missing = need - set(a.columns)
    if missing:
        raise ValueError(f"article file lacks columns {sorted(missing)}")
    a = a.dropna(subset=["published_at", "title"]).copy()
    a["published_at"] = pd.to_datetime(a["published_at"], utc=True, errors="coerce", format="ISO8601")
    a = a.dropna(subset=["published_at"])
    a = a[~a["domain"].isin(EXCLUDED_DOMAINS)]
    if "domain_rank" not in a:
        a["domain_rank"] = np.nan
    a["domain_rank"] = pd.to_numeric(a["domain_rank"], errors="coerce").fillna(10**9)
    a["title"] = a["title"].astype(str).str.strip()
    return a.reset_index(drop=True)


_SOURCE_TAIL = re.compile(r"(\s*[-|]\s*(the economic times|economic times|wsj|reuters|bloomberg|cnbc|yahoo finance|moneycontrol)"
                          r"|,\s*et[a-z]+world|,\s*et[a-z]+)\s*$", re.I)


def _norm_title(t: str) -> str:
    """Lower-case, strip a trailing source tag ('- The Economic Times', ', ETEnergyworld') and punctuation,
    so the same syndicated story counts once."""
    t = _SOURCE_TAIL.sub("", t.strip())
    return re.sub(r"[^a-z0-9 ]+", "", t.lower()).strip()


def assign_trading_day(published_utc: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """The trading day each article belongs to (NaT if after the last trading day)."""
    local = published_utc.dt.tz_convert(CUTOFF_TZ)
    minutes = local.dt.hour * 60 + local.dt.minute
    day = local.dt.normalize().dt.tz_localize(None)
    day = day.where(minutes < CUTOFF_MINUTES, day + pd.Timedelta(days=1))   # after the close: next day
    td = pd.DatetimeIndex(trading_days).sort_values()
    pos = td.searchsorted(day.to_numpy(), side="left")                       # next trading day on or after
    out = pd.Series(pd.NaT, index=published_utc.index, dtype="datetime64[ns]")
    ok = pos < len(td)
    out[ok] = td[pos[ok]]
    return out


# A headline whose subject is the oil price and whose verb is a price move reports the tape, not news.
# Decision of 22 Nov 2026: such headlines are dropped so the slots go to stories about supply, demand,
# OPEC, geopolitics and inventories. The rule is a fixed word list; it has no opinion.
_COMMODITY = r"(oil|crude|brent|wti|petrol(?:eum)?|diesel|gasoline)"
_PRICE_SUBJECT = rf"\b{_COMMODITY}\b[^.:;]{{0,40}}?\b(price|prices|futures)\b|\b(price|prices) of {_COMMODITY}\b"
_PRICE_VERB = (r"\b(rise|rises|rising|rose|fall|falls|falling|fell|dip|dips|dipped|slip|slips|slipped|slide|slides|slid|gain|gains|gained|"
               r"drop|drops|dropped|climb|climbs|climbed|jump|jumps|jumped|surge|surges|surged|tumble|tumbles|tumbled|plunge|plunges|plunged|"
               r"rally|rallies|rallied|rebound|rebounds|rebounded|edge|edges|edged|tick|ticks|ticked|steady|steadies|steadied|hold|holds|held|"
               r"settle|settles|settled|ease|eases|eased|extend|extends|extended|hit|hits|head|heads|headed|set for|on track|trade|trades|traded|"
               r"up|down|higher|lower|flat|unchanged|mixed|little changed|near|above|below|top|tops|topped|"
               r"soar|soars|soared|spike|spikes|spiked|sink|sinks|sank|slump|slumps|slumped|crash|crashes|crashed|retreat|retreats|retreated|"
               r"hover|hovers|hovered|cross|crosses|crossed|past|breach|breaches|breached|firm|firms|firmed|weaken|weakens|weakened|"
               r"recover|recovers|recovered|pare|pares|pared|snap|snaps|snapped|notch|notches|notched|post|posts|posted|log|logs|logged)\b")
_PRICE_TODAY = r"\b(oil|crude|brent|wti)\b.{0,20}\b(price|prices)\b.{0,12}\btoday\b|\bprice today\b|\bprices today\b"
# (a) '<commodity> ... price(s)/futures ... <move>' within 30 characters; (b) the bare commodity followed at once by
# the move ('Brent slips', 'Crude heads for weekly loss', 'Oil steadies'); (c) 'oil price today'.
PRICE_REPORT = re.compile(rf"(({_PRICE_SUBJECT}).{{0,30}}({_PRICE_VERB}))"
                          rf"|(\b{_COMMODITY}\b(\s+(crude|oil|futures))?\s+({_PRICE_VERB}))"
                          rf"|({_PRICE_TODAY})", re.I)


def is_price_report(title: str) -> bool:
    """True for 'Oil prices dip over 1% as ...', 'Brent slips', 'Crude heads for weekly gain', 'Oil price today: ...'."""
    return bool(PRICE_REPORT.search(title))


_ABBREV = re.compile(r"\b(U\.S|U\.K|U\.N|E\.U|Inc|Ltd|Co|Corp|Mr|Mrs|Ms|Dr|St|No|vs|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.", re.I)
_FURNITURE = re.compile(r"min read|minutes? read|quick read|^by |\breuters\b|\bbloomberg\b|alliance news|\bgmt\b|\b\d{1,2}:\d{2}\b|"
                        r"\b(mon|tue|wed|thu|fri|sat|sun)\w*,? \d{1,2} \w+ 20\d\d|updated|published|share this|advertisement|"
                        r"click here|subscribe|sign up|read more|getty|photo|image", re.I)


def first_sentence(text, title: str = "", max_words: int = FIRST_SENTENCE_WORDS) -> str:
    """The first real sentence of the article body, cut at max_words. Mechanical: no model, no paraphrase.
    Skips lines that are site furniture (bylines, timestamps, 'min read'), the repeated title, and
    fragments shorter than 40 characters; protects common abbreviations (U.S., Inc.) from the sentence cut."""
    if not isinstance(text, str) or not text.strip():
        return ""
    nt = _norm_title(title) if title else ""
    for raw in text.split("\n"):
        line = re.sub(r"\s+", " ", raw).strip()
        if len(line) < 40 or _FURNITURE.search(line) or (nt and _norm_title(line).startswith(nt)):
            continue
        prot = _ABBREV.sub(lambda m: m.group(0).replace(".", "\x00"), line)
        m = re.search(r"(.+?[.!?])(\s|$)", prot)
        sent = (m.group(1) if m else prot).replace("\x00", ".").strip()
        if len(sent) < 40:
            continue
        words = sent.split()
        return " ".join(words[:max_words]) + ("…" if len(words) > max_words else "")
    return ""


def dedupe(a: pd.DataFrame) -> pd.DataFrame:
    a = a.sort_values("published_at").copy()
    a["_key"] = a["title"].map(_norm_title)
    a = a[~a["_key"].duplicated(keep="first")]
    return a.drop(columns="_key")


def digest_text(day_articles: pd.DataFrame, max_headlines: int = MAX_HEADLINES, max_tokens: int = MAX_TOKENS,
                by_quality: bool = False, by_rank: bool = False) -> tuple[str, int, int]:
    """The block the player sees for one day. Returns (text, headlines shown, price reports dropped).
    by_quality=True (v2) orders by the fixed source list first, then by site size.
    by_rank=True (v3) orders by the master corpus's daily_rank, most relevant first."""
    n_all = len(day_articles)
    if n_all == 0:
        return "HEADLINES (published before today's close): none collected today.", 0, 0
    keep = day_articles[~day_articles["title"].map(is_price_report)]
    dropped = n_all - len(keep)
    if keep.empty:
        return (f"HEADLINES (published before today's close): {n_all} collected, all of them reports of the day's "
                f"price move, none shown."), 0, dropped
    if by_rank:
        d = keep.sort_values(["daily_rank", "published_at"])
        order = "most relevant first"
    elif by_quality:
        d = keep.assign(_q=keep["domain"].map(source_order)).sort_values(["_q", "domain_rank", "published_at"]).drop(columns="_q")
        order = "best sources first"
    else:
        d = keep.sort_values(["domain_rank", "published_at"])
        order = "biggest outlets first"
    header = (f"HEADLINES (published before today's close; {n_all} collected, {dropped} reports of the day's price move "
              f"set aside, {order}):")
    lines, used = [], 0
    budget = max_tokens - estimate_tokens(header)
    for r in d.itertuples():
        sent = first_sentence(getattr(r, "text", ""), r.title)
        line = f"- {r.title} ({r.domain})" + (f" {sent}" if sent else "")
        cost = estimate_tokens(line)
        if len(lines) >= max_headlines or used + cost > budget:
            if lines:            # budget full: stop
                break
            line = line[: max(0, (budget) * 4)]      # a single very long first item: cut, never skip the day
            cost = estimate_tokens(line)
        lines.append(line); used += cost
    return "\n".join([header, *lines]), len(lines), dropped


def memory_block(a: pd.DataFrame, trading_days: pd.DatetimeIndex, t, days: int = V2_MEMORY_DAYS, per_day: int = V2_MEMORY_PER_DAY) -> str:
    """v2: the top headlines of each of the previous `days` trading days, dated, titles only.
    Every one of them was published before its own day's close, so before today's."""
    td = pd.DatetimeIndex(trading_days)
    i = td.get_loc(pd.Timestamp(t))
    prev = td[max(0, i - days): i]
    lines = []
    for d in prev:
        day = a[(a["trading_day"] == d) & ~a["title"].map(is_price_report)]
        if day.empty:
            continue
        day = day.assign(_q=day["domain"].map(source_order)).sort_values(["_q", "domain_rank", "published_at"])
        for r in day.head(per_day).itertuples():
            lines.append(f"- {d:%a %d %b}: {r.title}")
    if not lines:
        return "EARLIER THIS WEEK: nothing collected."
    return "EARLIER THIS WEEK (top headlines of the previous trading days):\n" + "\n".join(lines)


def build_digests(articles: pd.DataFrame, md: Market, start: str, end: str, version: int = 1) -> tuple[dict[str, str], pd.DataFrame]:
    """One digest per decision day in the window, plus the public daily counts.
    version=1: the digest of 22 Nov 2026 (10 headlines, ~450 tokens, biggest outlets first).
    version=2: 12 headlines, ~900 tokens, best sources first, plus the five-day memory block."""
    dds = decision_dates(md, start, end)
    a = dedupe(articles)
    a["trading_day"] = assign_trading_day(a["published_at"], md.bars.index)
    a = a[a["trading_day"].notna()]
    digests, rows = {}, []
    for t in dds:
        day = a[a["trading_day"] == t]
        if version == 1:
            text, shown, dropped = digest_text(day)
        else:
            text, shown, dropped = digest_text(day, V2_MAX_HEADLINES, V2_MAX_TOKENS, by_quality=True)
            text = text + "\n\n" + memory_block(a, md.bars.index, t)
        digests[str(t.date())] = text
        rows.append({"decision_date": str(t.date()), "n_articles": int(len(day)), "n_price_reports": dropped,
                     "n_shown": shown, "n_domains": int(day["domain"].nunique()), "digest_tokens": estimate_tokens(text)})
    return digests, pd.DataFrame(rows)


def build_digests_v3(top: pd.DataFrame, md: Market, start: str, end: str) -> tuple[dict[str, str], pd.DataFrame]:
    """One digest per decision day from the ranked master corpus (load_master). A story counts for the trading
    day of its seen_utc under the same 14:30 New York rule; the day's stories are taken in daily_rank order
    (the corpus's own ranking: relevance x timeliness) after the tape filter; at most V3_MAX_HEADLINES in
    about V3_MAX_TOKENS. No memory block, no sizes: only the feed changes against v1."""
    dds = decision_dates(md, start, end)
    a = top.copy()
    a["trading_day"] = assign_trading_day(a["published_at"], md.bars.index)
    a = a[a["trading_day"].notna()]
    digests, rows = {}, []
    for t in dds:
        day = a[a["trading_day"] == t]
        text, shown, dropped = digest_text(day, V3_MAX_HEADLINES, V3_MAX_TOKENS, by_rank=True)
        digests[str(t.date())] = text
        rows.append({"decision_date": str(t.date()), "n_articles": int(len(day)), "n_price_reports": dropped,
                     "n_shown": shown, "n_domains": int(day["domain"].nunique()),
                     "n_gov": int((day["source_type"] == "gov").sum()), "digest_tokens": estimate_tokens(text)})
    return digests, pd.DataFrame(rows)


def shuffled_mapping(dates: list[str], seed: int = SHUFFLE_SEED) -> dict[str, str]:
    """A derangement: every day gets another day's digest, each digest used once, none on its own day."""
    rng = np.random.default_rng(seed)
    n = len(dates)
    if n < 2:
        return {d: d for d in dates}
    perm = rng.permutation(n)
    while (perm == np.arange(n)).any():      # resample until no fixed point (a few tries at most)
        perm = rng.permutation(n)
    return {dates[i]: dates[perm[i]] for i in range(n)}


def save_digests(digests: dict[str, str], counts: pd.DataFrame, folder: str | Path, mapping: dict[str, str] | None = None,
                 version: int = 1) -> None:
    """digests -> news_digests[_v2].jsonl (LOCAL, gitignored); counts -> news_daily_counts[_v2].csv (public);
    shuffled mapping -> news_shuffle.json (public: dates only; the same mapping serves both versions)."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    tag = "" if version == 1 else f"_v{version}"
    with open(folder / f"news_digests{tag}.jsonl", "w") as f:
        for d, text in digests.items():
            f.write(json.dumps({"decision_date": d, "digest": text}) + "\n")
    counts.to_csv(folder / f"news_daily_counts{tag}.csv", index=False)
    if mapping is not None:
        (folder / "news_shuffle.json").write_text(json.dumps(mapping, indent=1))


def load_digests(folder: str | Path, version: int = 1) -> dict[str, str]:
    tag = "" if version == 1 else f"_v{version}"
    out = {}
    for line in open(Path(folder) / f"news_digests{tag}.jsonl"):
        r = json.loads(line); out[r["decision_date"]] = r["digest"]
    return out
