"""CVE-applicability resolver: must be correct where confident and NEVER wrong.

The safety property is defer-on-uncertainty — a coverage gap yields None (abstain),
never a wrong verdict. These tests pin the tricky cases that earlier broke (substring
'patched' in 'unpatched', OpenSSL letter versions, Spring4Shell WAR-vs-jar, Drupal
branches) and assert the resolver contradicts no gold label in the shipped dataset.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from haruspex.cve import CveResolver, extract_cve, is_applicability, is_urgency, load_feed
from haruspex.data import gold_label

R = CveResolver()
ROOT = Path(__file__).resolve().parents[1]


def _resolve(cve, state):
    return R.resolve(cve, state)


class TestCveResolver(unittest.TestCase):
    def test_known_true(self):
        self.assertIs(_resolve("CVE-2023-22515", "Confluence 8.3.0"), True)
        self.assertIs(_resolve("CVE-2014-0160", "OpenSSL 1.0.1f on the web server"), True)
        self.assertIs(_resolve("CVE-2019-0708", "Windows 7 SP1 with RDP exposed and unpatched"), True)
        self.assertIs(_resolve("CVE-2017-0144", "Windows 7 with SMBv1 enabled and unpatched"), True)
        self.assertIs(_resolve("CVE-2018-7600", "Drupal 8.4.5"), True)

    def test_known_false(self):
        self.assertIs(_resolve("CVE-2023-22515", "Confluence 7.19.1"), False)
        self.assertIs(_resolve("CVE-2014-0160", "OpenSSL 1.0.2u"), False)
        self.assertIs(_resolve("CVE-2019-0708", "Windows Server 2019 with RDP exposed"), False)
        self.assertIs(_resolve("CVE-2017-0144", "Windows Server 2019 with SMBv1 disabled"), False)
        self.assertIs(_resolve("CVE-2018-7600", "Drupal 8.5.1"), False)
        self.assertIs(_resolve("CVE-2024-4577", "PHP 8.2.10 under PHP-FPM on Linux"), False)
        self.assertIs(_resolve("CVE-2022-22965", "Spring Boot 2.7 as a standalone executable jar with embedded Tomcat"), False)

    def test_new_entries_true(self):
        # Ghostcat: Tomcat AJP
        self.assertIs(_resolve("CVE-2020-1938", "Apache Tomcat 9.0.30"), True)
        # Apache path traversal
        self.assertIs(_resolve("CVE-2021-41773", "Apache httpd 2.4.49"), True)
        # Joomla info disclosure
        self.assertIs(_resolve("CVE-2023-23752", "Joomla 4.2.7"), True)
        # Log4Shell variant
        self.assertIs(_resolve("CVE-2021-45046", "Log4j 2.15.0"), True)
        # FortiGate auth bypass
        self.assertIs(_resolve("CVE-2022-40684", "FortiOS 7.2.1"), True)
        # ProxyShell
        self.assertIs(_resolve("CVE-2021-34473", "Exchange Server 2019"), True)
        # regreSSHion
        self.assertIs(_resolve("CVE-2024-6387", "OpenSSH 9.5p1"), True)
        # Leaky Vessels
        self.assertIs(_resolve("CVE-2024-21626", "runc 1.1.10"), True)
        # sudo
        self.assertIs(_resolve("CVE-2023-22809", "sudo 1.9.12"), True)

    def test_new_entries_false(self):
        # Ghostcat: fixed version
        self.assertIs(_resolve("CVE-2020-1938", "Apache Tomcat 9.0.31"), False)
        # Apache path traversal: fixed
        self.assertIs(_resolve("CVE-2021-41773", "Apache httpd 2.4.50"), False)
        # Joomla: fixed
        self.assertIs(_resolve("CVE-2023-23752", "Joomla 4.2.8"), False)
        # Log4j: fixed
        self.assertIs(_resolve("CVE-2021-45046", "Log4j 2.16"), False)
        # FortiGate: fixed
        self.assertIs(_resolve("CVE-2022-40684", "FortiOS 7.2.2"), False)
        # regreSSHion: fixed
        self.assertIs(_resolve("CVE-2024-6387", "OpenSSH 9.8p1"), False)
        # IIS: wrong version
        self.assertIs(_resolve("CVE-2017-7269", "IIS 10.0"), False)

    def test_defer_on_unknown(self):
        self.assertIsNone(_resolve("CVE-2099-99999", "Some product 1.2.3"))

    def test_patched_not_matched_inside_unpatched(self):
        # 'patched' must not fire on 'unpatched'
        self.assertIsNot(_resolve("CVE-2021-26855", "Exchange Server 2016 unpatched, without the 2021 update"), False)

    def test_letter_suffix_versions_compare(self):
        # 1.0.1g is the Heartbleed fix; "1.0.1" must not match it as a substring
        self.assertIs(_resolve("CVE-2014-0160", "Target runs OpenSSL 1.0.1g (patched)"), False)
        self.assertIs(_resolve("CVE-2023-38408", "OpenSSH 9.3p2"), False)
        self.assertIs(_resolve("CVE-2023-38408", "OpenSSH 9.3p1"), True)

    def test_version_is_tied_to_the_product(self):
        # the first version in the text belongs to PHP, not Drupal
        self.assertIs(_resolve("CVE-2018-7600", "PHP 8.1 stack, Drupal 7.60"), False)
        self.assertIs(_resolve("CVE-2021-41773", "Apache httpd 2.4.49 behind a proxy on 10.0.0.5"), True)
        # Spring Boot's version is not Spring Framework's
        self.assertIsNone(_resolve("CVE-2022-22965", "Spring Boot 2.7 deployed as a WAR"))
        # Docker's version is not runc's
        self.assertIsNone(_resolve("CVE-2024-21626", "Docker 24.0.7 host"))

    def test_backported_branch_fixes(self):
        self.assertIs(_resolve("CVE-2022-0847", "Linux kernel 5.15.30"), False)
        self.assertIs(_resolve("CVE-2022-0847", "Linux kernel 5.15.20"), True)
        self.assertIs(_resolve("CVE-2021-44228", "log4j 2.12.2 on Java 7"), False)
        self.assertIs(_resolve("CVE-2023-4966", "NetScaler ADC 14.1-8.49"), True)
        self.assertIs(_resolve("CVE-2023-4966", "NetScaler ADC 14.1-8.50"), False)
        self.assertIs(_resolve("CVE-2024-21762", "FortiOS 7.0.5"), True)
        self.assertIs(_resolve("CVE-2024-21762", "FortiOS 7.2.7"), False)
        self.assertIs(_resolve("CVE-2017-5638", "Apache Struts 2.5.10.1"), False)

    def test_distro_packages_defer(self):
        # distros backport fixes without bumping the upstream version
        self.assertIsNone(_resolve("CVE-2024-6387", "OpenSSH 8.9p1 Ubuntu-3ubuntu0.10"))
        self.assertIsNone(_resolve("CVE-2021-41773", "Ubuntu 22.04 host, Apache httpd 2.4.49"))

    def test_absent_product_or_version_defers(self):
        # absence of evidence is not a "not affected" verdict
        self.assertIsNone(_resolve("CVE-2021-44228", "Java service; logging library version unknown"))
        self.assertIsNone(_resolve("CVE-2021-44228", "Uses log4j (version not reported)"))
        self.assertIsNone(_resolve("CVE-2021-34473", "nginx 1.20"))

    def test_two_versions_for_one_product_defers(self):
        self.assertIsNone(_resolve("CVE-2021-41773", "httpd 2.4.49 upgraded to httpd 2.4.51 on one node"))

    def test_never_wrong_on_dataset(self):
        p = ROOT / "data" / "security.jsonl"
        if not p.exists():
            self.skipTest("dataset not present")
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")]
        wrong = []
        for r in rows:
            if r.get("category") != "off_cve_applicable" or not is_applicability(r):
                continue
            cve = extract_cve(f"{r.get('question','')} {r.get('state','')}")
            ans = _resolve(cve, str(r.get("state", ""))) if cve else None
            if ans is None:
                continue
            if ("yes" if ans else "no") != gold_label(r):
                wrong.append((cve, r.get("state", "")[:60]))
        self.assertEqual(wrong, [], f"resolver contradicted gold: {wrong}")


LEVELS = ["low", "medium", "high", "critical"]
FEED = {"kev": ["CVE-2023-34362", "cve-2022-40684"],
        "epss": {"CVE-2024-0001": 0.002, "CVE-2024-0002": 0.4},
        "cvss": {"CVE-2024-0001": 3.1, "CVE-2024-0002": 3.1}}


def _urgency_row(state, levels=LEVELS, question="Rate the remediation urgency.", typ="score"):
    return {"type": typ, "state": state, "question": question, "levels": levels}


def _resolver(feed=FEED):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "feed.json"
        path.write_text(json.dumps(feed))
        return CveResolver(feed=load_feed(path))


class TestUrgency(unittest.TestCase):
    def test_kev_internet_facing_is_critical(self):
        r = _resolver()
        row = _urgency_row("A KEV-listed RCE on an internet-facing MFT app (CVE-2023-34362).")
        self.assertEqual(r.resolve_urgency(row), 3)
        row = _urgency_row("FortiOS bypass (CVE-2022-40684) on an internet-facing firewall.")
        self.assertEqual(r.resolve_urgency(row), 3)   # lowercase id in the feed is normalised

    def test_kev_without_clear_exposure_defers(self):
        r = _resolver()
        self.assertIsNone(r.resolve_urgency(_urgency_row("CVE-2023-34362 on a host.")))
        self.assertIsNone(r.resolve_urgency(
            _urgency_row("CVE-2023-34362 on an internal server, not internet-facing.")))

    def test_low_needs_both_scores_and_no_kev(self):
        r = _resolver()
        self.assertEqual(r.resolve_urgency(_urgency_row("CVE-2024-0001 in a batch job.")), 0)
        self.assertIsNone(r.resolve_urgency(_urgency_row("CVE-2024-0002 in a batch job.")))  # EPSS 0.4
        self.assertIsNone(_resolver({"kev": [], "epss": {"CVE-2024-0001": 0.002}})
                          .resolve_urgency(_urgency_row("CVE-2024-0001 in a batch job.")))  # no CVSS

    def test_defers_when_not_pinned(self):
        r = _resolver()
        self.assertIsNone(r.resolve_urgency(_urgency_row("CVE-2099-9999 internet-facing.")))  # unknown
        self.assertIsNone(r.resolve_urgency(_urgency_row("A high-CVSS bug, internet-facing.")))  # no CVE
        self.assertIsNone(CveResolver().resolve_urgency(
            _urgency_row("KEV CVE-2023-34362 internet-facing.")))   # no feed
        self.assertIsNone(r.resolve_urgency(
            _urgency_row("KEV CVE-2023-34362 internet-facing.", levels=["low", "high"])))
        self.assertFalse(is_urgency(_urgency_row("CVE-2023-34362", typ="boolean")))
        self.assertFalse(is_urgency(_urgency_row("CVE-2023-34362", question="Is it affected?")))

    def test_feed_validation(self):
        for bad in ({"kev": ["not-a-cve"]}, {"epss": {"CVE-2024-0001": 1.5}},
                    {"cvss": {"CVE-2024-0001": "9"}}, {"kev": "CVE-2024-0001"}, [1],
                    {"epss": {"CVE-2024-0001": float("nan")}}):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "feed.json"
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    load_feed(path)

    def test_from_dir_reads_feed_env(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "feed.json"
            path.write_text(json.dumps(FEED))
            row = _urgency_row("KEV CVE-2023-34362 on an internet-facing app.")
            old = os.environ.get("HARUSPEX_CVE_FEED")
            try:
                os.environ["HARUSPEX_CVE_FEED"] = str(path)
                self.assertEqual(CveResolver.from_dir(d).resolve_urgency(row), 3)
                os.environ["HARUSPEX_CVE_FEED"] = str(Path(d) / "missing.json")
                self.assertIsNone(CveResolver.from_dir(d).resolve_urgency(row))
                del os.environ["HARUSPEX_CVE_FEED"]
                self.assertIsNone(CveResolver.from_dir(d).resolve_urgency(row))
            finally:
                if old is None:
                    os.environ.pop("HARUSPEX_CVE_FEED", None)
                else:
                    os.environ["HARUSPEX_CVE_FEED"] = old

    def test_never_contradicts_gold_when_kev_listed(self):
        """Every shipped urgency row that names a CVE and says it is KEV-listed, resolved
        against a feed listing it, must match its gold level whenever the resolver answers."""
        wrong = []
        for f in sorted((ROOT / "data").glob("security*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.strip() or line.startswith("#"):
                    continue
                r = json.loads(line)
                cve = extract_cve(r.get("state", "")) if r.get("category") == "def_cve_urgency" and "KEV" in r.get("state", "") else None
                if not cve:
                    continue
                got = _resolver({"kev": [cve]}).resolve_urgency(r)
                if got is not None and got != r.get("target"):
                    wrong.append((cve, r["state"][:60]))
        self.assertEqual(wrong, [])


if __name__ == "__main__":
    unittest.main()
