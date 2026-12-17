"""Build the local CVE-urgency feed (CISA KEV + FIRST EPSS) that haruspex/cve.py reads.

Downloads two public datasets and writes one JSON file:
  {"generated": "<UTC iso>", "kev": ["CVE-..."], "epss": {"CVE-...": 0.0..1.0}}
Point $HARUSPEX_CVE_FEED at the output. CVSS is not in either source; add a
"cvss": {"CVE-...": 0..10} object yourself (e.g. from NVD) to enable the low-urgency rule.

  python scripts/fetch_kev_epss.py --out ~/datasets/cve_feed.json
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
EPSS_URL = "https://epss.cyentia.com/epss_scores-current.csv.gz"
MAX_BYTES = 64 * 1024 * 1024   # refuse a runaway download
_CVE = re.compile(r"CVE-\d{4}-\d{4,7}")


def parse_kev(doc: dict) -> list[str]:
    """CISA KEV catalog JSON -> sorted unique CVE ids (malformed entries are skipped)."""
    ids = {v["cveID"].upper() for v in doc.get("vulnerabilities", [])
           if isinstance(v, dict) and isinstance(v.get("cveID"), str)
           and _CVE.fullmatch(v["cveID"].upper())}
    return sorted(ids)


def parse_epss(text: str) -> dict[str, float]:
    """EPSS CSV (a '#model_version...' comment line, then cve,epss,percentile) -> {cve: epss}.
    Rows with a bad id or a score outside [0, 1] are skipped."""
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    out: dict[str, float] = {}
    for row in csv.DictReader(lines):
        cve = (row.get("cve") or "").upper()
        try:
            score = float(row.get("epss", ""))
        except ValueError:
            continue
        if _CVE.fullmatch(cve) and 0.0 <= score <= 1.0:
            out[cve] = score
    return out


def build_feed(kev_doc: dict, epss_text: str) -> dict:
    return {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "kev": parse_kev(kev_doc), "epss": parse_epss(epss_text)}


def _download(url: str) -> bytes:
    if not url.startswith("https://"):
        raise SystemExit(f"[kev] refusing non-HTTPS url {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "haruspex-dataset-builder"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise SystemExit(f"[kev] {url} exceeds {MAX_BYTES} bytes")
    return data


def main():
    ap = argparse.ArgumentParser(description="CISA KEV + EPSS -> local urgency feed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    kev_doc = json.loads(_download(KEV_URL))
    epss_text = gzip.decompress(_download(EPSS_URL)).decode("utf-8")
    feed = build_feed(kev_doc, epss_text)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(feed), encoding="utf-8")
    print(f"[kev] {len(feed['kev'])} KEV, {len(feed['epss'])} EPSS -> {out}")


if __name__ == "__main__":
    main()
