"""Worldwide Open-Source Intelligence (OSINT) Harvester.

Supports dynamic, query-driven global intelligence gathering with 3-tier resilience:
1. Live GDELT 2.0 DOC API (keyless worldwide news, domains, tone, timestamps).
2. Live Global Google News RSS Failover (rate-limit-proof worldwide query engine).
3. Curated Global Demo Dataset (offline fallback).
"""

from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote_plus, urlencode

import requests

from src.config import INTELLIGENCE_DOMAINS, settings
from src.ingestion.global_gazetteer import geocode_text
from src.ingestion.models import EnrichedOSINTEvent

logger = logging.getLogger(__name__)

# Noise / social / low-signal domains to filter out
DOMAIN_BLACKLIST = {
    "blogspot.com",
    "wordpress.com",
    "pinterest.com",
    "reddit.com",
    "youtube.com",
    "facebook.com",
    "twitter.com",
    "x.com",
    "tiktok.com",
    "instagram.com",
}

# Dedicated sports, entertainment, and lifestyle outlets excluded in Strict OSINT mode
SPORTS_ENTERTAINMENT_DOMAINS = {
    "espn.com",
    "theathletic.com",
    "nytimes.com/athletic",
    "tsn.ca",
    "sportsnet.ca",
    "bleacherreport.com",
    "cbssports.com",
    "nbcsports.com",
    "skysports.com",
    "goal.com",
    "nhl.com",
    "nba.com",
    "nfl.com",
    "mlb.com",
    "fifa.com",
    "tmz.com",
    "variety.com",
    "people.com",
    "hollywoodreporter.com",
    "billboard.com",
    "rollingstone.com",
    "pitchfork.com",
    "eonline.com",
    "ign.com",
    "gamespot.com",
    "polygon.com",
    "kotaku.com",
    "atlasobscura.com",
}

NOISE_HEADLINE_REGEX = re.compile(
    r"\b("
    r"nhl|nba|nfl|mlb|mls|fifa|uefa|concacaf|chl|ncaa|ufc|wwe|f1|formula 1|"
    r"premier league|champions league|world cup|world junior|stanley cup|super bowl|"
    r"playoffs?|championship|semifinal|quarterfinal|goalie|quarterback|touchdown|"
    r"hat trick|slam dunk|free agent|draft pick|roster|head coach|hockey night|"
    r"world aquatics|olympic medal|eurovision|box office|theme song|red carpet|"
    r"things to do|places to visit|best restaurants|recipe|horoscope|celebrity|"
    r"album review|movie review|season finale|trailer drops|concert tour|"
    r"preview:\s|v\s+\w+:\s*preview|vs\.?\s+\w+:\s*preview"
    r")\b",
    re.IGNORECASE,
)

# Default broad worldwide OSINT query when no custom user query is entered
DEFAULT_GLOBAL_GDELT_QUERY = (
    '("geopolitical" OR "maritime" OR "cyberattack" OR "ransomware" OR "subsea cable" '
    'OR "shipping" OR "sanctions" OR "missile" OR "earthquake" OR "power grid" '
    'OR "Strait of Hormuz" OR "Red Sea" OR "Taiwan Strait" OR "Panama Canal") sourcelang:eng'
)

DEFAULT_GLOBAL_RSS_QUERY = (
    "geopolitics OR maritime shipping OR cyberattack OR subsea cable OR conflict OR earthquake"
)


def is_noise_article(title: str, domain: str) -> bool:
    """Return True if an article is sports, entertainment, or lifestyle fluff."""
    dom = (domain or "").lower().strip()
    if any(dom == bad or dom.endswith("." + bad) for bad in SPORTS_ENTERTAINMENT_DOMAINS):
        return True
    if NOISE_HEADLINE_REGEX.search(title or ""):
        return True
    return False


def classify_intelligence_domain(text: str) -> Tuple[str, List[str]]:
    """Classify a headline/snippet into one of the 6 OpenSight intelligence domains, or GENERAL."""
    text_lower = (text or "").lower()
    best_domain = "GENERAL"
    best_score = 0
    all_matched: List[str] = []

    for dom_id, dom_cfg in INTELLIGENCE_DOMAINS.items():
        matched = [
            kw for kw in dom_cfg.keywords
            if re.search(rf"\b{re.escape(kw)}\b", text_lower)
        ]
        all_matched.extend(matched)
        if len(matched) > best_score:
            best_score = len(matched)
            best_domain = dom_id

    # Deduplicate matched keywords preserving order
    unique_matched = list(dict.fromkeys(all_matched))
    return best_domain, unique_matched


class GlobalOSINTHarvester:
    """Harvests, geocodes, classifies, and normalizes worldwide OSINT reports."""

    def __init__(self, offline_demo_mode: Optional[bool] = None, data_dir: Optional[Path] = None):
        self.offline_demo_mode = (
            offline_demo_mode if offline_demo_mode is not None else settings.offline_demo_mode
        )
        self.data_dir = data_dir or settings.data_dir
        self.sample_file = self.data_dir / "sample_global_events.json"

    def fetch_global_events(
        self,
        query: Optional[str] = None,
        hours_back: int = 72,
        max_records: int = 40,
        region_hint: Optional[str] = None,
        strict_osint: bool = True,
    ) -> Tuple[List[EnrichedOSINTEvent], str]:
        """Fetch worldwide OSINT events for an optional user query.

        Returns:
            Tuple of (events, feed_source_label) where feed_source_label is one of:
            'LIVE_GDELT', 'LIVE_RSS', or 'OFFLINE_DEMO'.
        """
        clean_query = (query or "").strip()

        if self.offline_demo_mode:
            events = self._load_offline_dataset(query=clean_query)
            return events, "OFFLINE_DEMO"

        # Tier 1: Live GDELT 2.0 DOC API
        try:
            events = self._query_live_gdelt(
                query=clean_query,
                hours_back=hours_back,
                max_records=max_records,
                region_hint=region_hint,
                strict_osint=strict_osint,
            )
            if events:
                return events, "LIVE_GDELT"
        except Exception as exc:
            logger.warning(f"GDELT 2.0 query failed ({exc}). Failing over to Live Global RSS.")

        # Tier 2: Live Global RSS Stream
        try:
            rss_events = self._fetch_live_rss_feed(
                query=clean_query,
                hours_back=hours_back,
                max_records=max_records,
                region_hint=region_hint,
                strict_osint=strict_osint,
            )
            if rss_events:
                return rss_events, "LIVE_RSS"
        except Exception as exc:
            logger.warning(f"Live RSS failover failed ({exc}). Falling back to offline global dataset.")

        # Tier 3: Curated Global Demo Dataset
        return self._load_offline_dataset(query=clean_query), "OFFLINE_DEMO"

    def _query_live_gdelt(
        self,
        query: str,
        hours_back: int,
        max_records: int,
        region_hint: Optional[str] = None,
        strict_osint: bool = True,
    ) -> List[EnrichedOSINTEvent]:
        """Execute HTTP query against GDELT 2.0 DOC API."""
        if query:
            safe_q = query.replace('"', "").strip()
            base_q = f'("{safe_q}")' if " OR " not in safe_q else f"({safe_q})"
            if strict_osint and not NOISE_HEADLINE_REGEX.search(safe_q):
                query_string = f"{base_q} -sports -basketball -hockey -soccer -celebrity sourcelang:eng"
            else:
                query_string = f"{base_q} sourcelang:eng"
        else:
            query_string = DEFAULT_GLOBAL_GDELT_QUERY

        params = {
            "query": query_string,
            "mode": "artlist",
            "maxrecords": str(min(max_records, 100)),
            "format": "json",
            "timespan": f"{hours_back}h",
        }
        url = f"https://api.gdeltproject.org/api/v2/doc/doc?{urlencode(params)}"
        response = requests.get(url, timeout=6)
        response.raise_for_status()

        data = response.json()
        articles_raw = data.get("articles", [])
        if not articles_raw:
            return []

        events: List[EnrichedOSINTEvent] = []
        for idx, art in enumerate(articles_raw):
            domain = art.get("domain", "").lower().strip()
            if not domain or domain in DOMAIN_BLACKLIST:
                continue

            title = art.get("title", "").strip()
            if len(title) < 15:
                continue
            if strict_osint and is_noise_article(title, domain):
                continue

            timestamp_utc = self._parse_gdelt_timestamp(art.get("seendate", ""))
            domain_cat, matched_kw = classify_intelligence_domain(title)
            lat, lon, region, loc_name = geocode_text(title, fallback_region=region_hint, query_hint=query)

            tone_score = 0.0
            raw_tone = art.get("tone")
            if raw_tone:
                try:
                    tone_score = float(str(raw_tone).split(",")[0])
                except (ValueError, IndexError):
                    tone_score = 0.0

            goldstein = self._estimate_goldstein(tone_score, matched_kw, title)

            events.append(
                EnrichedOSINTEvent(
                    event_id=f"EVT_GDELT_{idx+1:04d}",
                    title=title,
                    url=art.get("url", ""),
                    domain=domain,
                    timestamp_utc=timestamp_utc,
                    latitude=lat,
                    longitude=lon,
                    sector=region,
                    goldstein_scale=goldstein,
                    tone_polarity=tone_score,
                    tone_variance=1.4,
                    keywords_matched=matched_kw,
                    raw_snippet=title,
                    domain_category=domain_cat,
                    location_name=loc_name,
                )
            )
        return events

    def _fetch_live_rss_feed(
        self,
        query: str,
        hours_back: int = 72,
        max_records: int = 40,
        region_hint: Optional[str] = None,
        strict_osint: bool = True,
    ) -> List[EnrichedOSINTEvent]:
        """Harvest live worldwide news via Google News RSS search (keyless, high availability)."""
        days = max(1, min(14, round(hours_back / 24)))
        if query:
            if strict_osint and not NOISE_HEADLINE_REGEX.search(query):
                # Shape location/general queries toward OSINT domains and exclude sports/entertainment noise
                search_terms = (
                    f'({query}) (security OR geopolitics OR government OR cyber OR maritime OR '
                    f'infrastructure OR energy OR trade OR conflict OR disaster) '
                    f'-NHL -NBA -NFL -MLB -FIFA -playoffs -championship -celebrity'
                )
            else:
                search_terms = query
        else:
            search_terms = DEFAULT_GLOBAL_RSS_QUERY

        rss_url = (
            f"https://news.google.com/rss/search?q={quote_plus(search_terms)}+when:{days}d"
            "&hl=en-US&gl=US&ceid=US:en"
        )
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
        }
        response = requests.get(rss_url, headers=headers, timeout=12)
        response.raise_for_status()

        root = ET.fromstring(response.text)
        items = root.findall(".//item")
        if not items:
            return []

        events: List[EnrichedOSINTEvent] = []
        for idx, item in enumerate(items):
            if len(events) >= max_records:
                break
            title_el = item.find("title")
            link_el = item.find("link")
            source_el = item.find("source")
            pub_el = item.find("pubDate")

            raw_title = title_el.text.strip() if title_el is not None and title_el.text else ""
            title = re.sub(r"\s+-\s+[^-]{2,50}$", "", raw_title).strip() or raw_title
            url_str = link_el.text.strip() if link_el is not None and link_el.text else ""
            source_name = (
                source_el.text.strip().lower().replace(" ", "")
                if source_el is not None and source_el.text
                else "news.global"
            )
            source_url = source_el.attrib.get("url", "") if source_el is not None else ""
            domain = self._extract_domain(source_url) or source_name

            if len(title) < 15 or domain in DOMAIN_BLACKLIST:
                continue
            if strict_osint and is_noise_article(title, domain):
                continue

            timestamp_utc = self._parse_rss_timestamp(pub_el.text if pub_el is not None else "")
            domain_cat, matched_kw = classify_intelligence_domain(title)
            lat, lon, region, loc_name = geocode_text(title, fallback_region=region_hint, query_hint=query)
            tone = self._estimate_tone_from_text(title)
            goldstein = self._estimate_goldstein(tone, matched_kw, title)

            events.append(
                EnrichedOSINTEvent(
                    event_id=f"EVT_RSS_{idx+1:04d}",
                    title=title,
                    url=url_str,
                    domain=domain,
                    timestamp_utc=timestamp_utc,
                    latitude=lat,
                    longitude=lon,
                    sector=region,
                    goldstein_scale=goldstein,
                    tone_polarity=tone,
                    tone_variance=1.2,
                    keywords_matched=matched_kw,
                    raw_snippet=title,
                    domain_category=domain_cat,
                    location_name=loc_name,
                )
            )
        return events

    def _load_offline_dataset(self, query: str = "") -> List[EnrichedOSINTEvent]:
        """Load curated worldwide OSINT events from local JSON, optionally filtered by query."""
        if not self.sample_file.exists():
            raise FileNotFoundError(f"Offline global dataset not found at {self.sample_file}")

        with open(self.sample_file, "r", encoding="utf-8") as f:
            records = json.load(f)

        events: List[EnrichedOSINTEvent] = []
        for r in records:
            events.append(
                EnrichedOSINTEvent(
                    event_id=r["event_id"],
                    title=r["title"],
                    url=r["url"],
                    domain=r["domain"],
                    timestamp_utc=r["timestamp_utc"],
                    latitude=float(r["latitude"]),
                    longitude=float(r["longitude"]),
                    sector=r["sector"],
                    goldstein_scale=float(r["goldstein_scale"]),
                    tone_polarity=float(r["tone_polarity"]),
                    tone_variance=float(r.get("tone_variance", 1.0)),
                    keywords_matched=r.get("keywords_matched", []),
                    raw_snippet=r.get("raw_snippet", r["title"]),
                    domain_category=r.get("domain_category", "GEOPOLITICS"),
                    location_name=r.get("location_name", "Global"),
                )
            )

        if query:
            q_terms = [t.lower() for t in re.split(r"\s+", query) if len(t) > 2]
            if q_terms:
                matched = [
                    e for e in events
                    if any(
                        t in e.title.lower()
                        or t in e.location_name.lower()
                        or t in e.sector.lower()
                        or t in e.domain_category.lower()
                        for t in q_terms
                    )
                ]
                if matched:
                    return matched
        return events

    @staticmethod
    def _extract_domain(url_str: str) -> str:
        if not url_str:
            return ""
        m = re.search(r"https?://(?:www\.)?([^/]+)", url_str.lower())
        return m.group(1) if m else ""

    @staticmethod
    def _parse_gdelt_timestamp(seendate: str) -> str:
        if not seendate:
            return datetime.now(timezone.utc).isoformat()
        clean = re.sub(r"[^0-9]", "", seendate)
        if len(clean) >= 14:
            try:
                return datetime.strptime(clean[:14], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).isoformat()
            except ValueError:
                pass
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _parse_rss_timestamp(pub_date: str) -> str:
        if not pub_date:
            return datetime.now(timezone.utc).isoformat()
        try:
            from email.utils import parsedate_to_datetime
            dt = parsedate_to_datetime(pub_date)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
        except Exception:
            return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _estimate_tone_from_text(title: str) -> float:
        t = title.lower()
        neg_terms = {
            "attack", "strike", "ransomware", "breach", "fault", "disruption",
            "crisis", "blockade", "shortage", "drought", "earthquake", "warning",
            "alert", "clash", "missile", "drone", "sanctions", "outage",
        }
        pos_terms = {"agreement", "peace", "expands", "resumes", "treaty", "recovery", "aid"}
        neg_hits = sum(1 for w in neg_terms if w in t)
        pos_hits = sum(1 for w in pos_terms if w in t)
        return max(-9.0, min(6.0, round(pos_hits * 1.5 - neg_hits * 2.2 - 1.0, 1)))

    @staticmethod
    def _estimate_goldstein(tone_score: float, matched_keywords: List[str], title: str) -> float:
        base = max(-10.0, min(10.0, tone_score))
        high_severity = {
            "missile", "airstrike", "drone", "ransomware", "attack", "sabotage",
            "blockade", "blackout", "cable", "earthquake", "jamming", "breach",
        }
        combined = f"{title.lower()} {' '.join(kw.lower() for kw in matched_keywords)}"
        if any(term in combined for term in high_severity):
            base -= 2.5
        return max(-10.0, min(10.0, round(base, 1)))


# Backward-compatibility alias
GDELTHarvester = GlobalOSINTHarvester
