"""KEV/EPSS feed builder: parsing only, from fixtures (no network)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fetch_kev_epss import build_feed, parse_epss, parse_kev  # noqa: E402

KEV = {"vulnerabilities": [{"cveID": "CVE-2023-34362"}, {"cveID": "cve-2022-40684"},
                           {"cveID": "bogus"}, {"cveID": 5}, "x", {"cveID": "CVE-2023-34362"}]}
EPSS = ("#model_version:v2025.03.14,score_date:2026-01-01T00:00:00Z\n"
        "cve,epss,percentile\n"
        "CVE-2023-34362,0.94,0.99\nCVE-2024-0001,0.002,0.3\nCVE-2024-0002,1.7,0.9\n"
        "CVE-2024-0003,abc,0.1\nnot-a-cve,0.5,0.5\n")


class KevEpssTest(unittest.TestCase):
    def test_parse_kev_dedups_and_skips_malformed(self):
        self.assertEqual(parse_kev(KEV), ["CVE-2022-40684", "CVE-2023-34362"])

    def test_parse_epss_skips_comment_and_bad_rows(self):
        self.assertEqual(parse_epss(EPSS), {"CVE-2023-34362": 0.94, "CVE-2024-0001": 0.002})

    def test_build_feed_shape(self):
        feed = build_feed(KEV, EPSS)
        self.assertEqual(set(feed), {"generated", "kev", "epss"})


if __name__ == "__main__":
    unittest.main()
