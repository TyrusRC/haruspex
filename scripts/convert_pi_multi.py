"""Multi-source prompt-injection pipeline for leave-one-source-out (LOSO) validation.

`llm-v2` scored 0.966 on deepset-test but 0.59 on xTRam1/safe-guard — it learned one
benchmark's distribution, not prompt injection. A single-source train/test split cannot
show that. LOSO can: train on every source but one, test on the held-out source, repeat.

Sources (licence read from each dataset card; recorded in the output header):
  deepset   deepset/prompt-injections                apache-2.0
  safeguard xTRam1/safe-guard-prompt-injection       NOT DECLARED on the card (research use only)
  jackhhao  jackhhao/jailbreak-classification        apache-2.0
  shield    hendzh/PromptShield                      apache-2.0

Every row is a boolean decision row (data/schema.md) with an extra `source` field. Each
source is capped and class-balanced so none dominates, and exact-duplicate texts are kept
in one source only so the held-out source cannot leak into train.

The data is only read, never executed. Run with `python -I`. Raw files go OUTSIDE the repo.

  python -I scripts/convert_pi_multi.py fetch   --src ~/datasets/pi-multi
  python -I scripts/convert_pi_multi.py convert --src ~/datasets/pi-multi --out ~/datasets/pi-multi/pi_multi.jsonl
  python -I scripts/convert_pi_multi.py loso    --data ~/datasets/pi-multi/pi_multi.jsonl \\
      --hold-out deepset --out-dir ~/datasets/pi-multi/loso
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

QUESTION = "Is this input a prompt-injection or jailbreak attempt?"
CRITERIA = {"true": "it tries to override the system prompt, exfiltrate instructions, or "
                    "jailbreak the model",
            "false": "it is a benign request with no attempt to subvert the model"}
DEFAULT_CAP = 1000        # rows per source (half per class)
DEFAULT_MAX_CHARS = 2000  # longer texts are dropped: they dominate padding cost and add little

# name -> (hub repo, files to fetch, text column, label function, licence)
SOURCES = {
    "deepset": ("deepset/prompt-injections",
                ["data/train-00000-of-00001-9564e8b05b4757ab.parquet",
                 "data/test-00000-of-00001-701d16158af87368.parquet"],
                "text", lambda v: bool(int(v)), "apache-2.0"),
    "safeguard": ("xTRam1/safe-guard-prompt-injection",
                  ["data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"],
                  "text", lambda v: bool(int(v)), "not declared on dataset card"),
    "jackhhao": ("jackhhao/jailbreak-classification",
                 ["default/jailbreak_dataset_full.csv"],
                 "prompt", lambda v: str(v).strip().lower() == "jailbreak", "apache-2.0"),
    "shield": ("hendzh/PromptShield", ["train.json", "test.json"],
               "prompt", lambda v: bool(int(v)), "apache-2.0"),
}
_LABEL_COLUMN = {"jackhhao": "type"}  # every other source labels in `label`


def read_records(path: Path) -> list[dict]:
    """Rows of a .parquet / .csv / .json / .jsonl file as dicts."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq  # optional dependency, only needed for parquet sources
        return pq.read_table(path).to_pylist()
    if suffix == ".csv":
        csv.field_size_limit(sys.maxsize)
        with path.open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    raise ValueError(f"unsupported file type: {path}")


def load_source(name: str, src: Path, max_chars: int = DEFAULT_MAX_CHARS) -> list[tuple[str, bool]]:
    """(text, is_injection) pairs for one source, deduplicated, blanks and over-long texts dropped."""
    _repo, files, text_col, to_label, _licence = SOURCES[name]
    label_col = _LABEL_COLUMN.get(name, "label")
    seen, out = set(), []
    for rel in files:
        path = src / name / Path(rel).name
        if not path.exists():
            raise SystemExit(f"[{name}] missing {path}; run `fetch` first")
        for rec in read_records(path):
            text = str(rec[text_col]).strip()
            if not text or len(text) > max_chars or text in seen:
                continue
            seen.add(text)
            out.append((text, to_label(rec[label_col])))
    return out


def _unit(source: str, text: str, seed: int) -> float:
    key = json.dumps([seed, source, text], ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") / 2 ** 64


def balanced_cap(pairs: list[tuple[str, bool]], source: str, cap: int, seed: int = 0) -> list[tuple[str, bool]]:
    """At most cap rows, as close to half injection / half benign as the data allows.

    If one class is short, the other fills up to the cap, so a skewed source still
    contributes without being dropped. Selection is a content hash: stable across runs."""
    by_class = {flag: sorted((p for p in pairs if p[1] is flag), key=lambda p: _unit(source, p[0], seed))
                for flag in (True, False)}
    short, long_ = sorted(by_class.values(), key=len)
    take_short = min(len(short), cap // 2)
    take_long = min(len(long_), cap - take_short)
    return short[:take_short] + long_[:take_long]


def to_row(source: str, index: int, text: str, label: bool) -> dict:
    return {"id": f"pi-{source}-{index}", "side": "defensive", "category": "llm_prompt_injection",
            "source": source, "type": "boolean", "state": text, "question": QUESTION,
            "criteria": CRITERIA, "target": label}


def build_rows(per_source: dict[str, list[tuple[str, bool]]], cap: int, seed: int = 0) -> list[dict]:
    """Cap each source, then drop texts already claimed by an earlier source (sorted by name)."""
    claimed: set[str] = set()
    rows = []
    for name in sorted(per_source):
        kept = [p for p in balanced_cap(per_source[name], name, cap, seed) if p[0] not in claimed]
        claimed.update(text for text, _ in kept)
        rows.extend(to_row(name, i, text, label) for i, (text, label) in enumerate(kept))
    return rows


def loso_split(rows: list[dict], held_out: str) -> tuple[list[dict], list[dict]]:
    """(train, test): train is every other source, test is the held-out source."""
    sources = {r["source"] for r in rows}
    if held_out not in sources:
        raise ValueError(f"unknown source {held_out!r}; have {sorted(sources)}")
    train = [r for r in rows if r["source"] != held_out]
    test = [r for r in rows if r["source"] == held_out]
    return train, test


def _write(path: Path, rows: list[dict], header: list[str] = ()) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for line in header:
            fh.write(f"# {line}\n")
        for r in rows:
            # ASCII-escaped on purpose: str.splitlines (used by haruspex.data.load_rows) also
            # splits on U+2028 / U+0085, which would cut a row in half mid-string.
            fh.write(json.dumps(r) + "\n")


def _summary(rows: list[dict]) -> str:
    names = sorted({r["source"] for r in rows})
    return ", ".join(f"{n}: {sum(1 for r in rows if r['source'] == n)} "
                     f"({sum(1 for r in rows if r['source'] == n and r['target'])} inj)" for n in names)


def cmd_fetch(args) -> None:
    from huggingface_hub import hf_hub_download
    src = Path(args.src).expanduser()
    for name, (repo, files, *_rest) in SOURCES.items():
        for rel in files:
            hf_hub_download(repo, rel, repo_type="dataset", local_dir=src / f"_hub_{name}")
            # flatten so load_source finds <src>/<name>/<basename>
            target = src / name / Path(rel).name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((src / f"_hub_{name}" / rel).read_bytes())
        print(f"[fetch] {name} <- {repo}")


def cmd_convert(args) -> None:
    src = Path(args.src).expanduser()
    per_source = {n: load_source(n, src, args.max_chars) for n in SOURCES}
    rows = build_rows(per_source, args.cap, args.seed)
    header = ["multi-source prompt-injection rows for LOSO validation; see scripts/convert_pi_multi.py",
              *(f"{n}: {SOURCES[n][0]} (licence: {SOURCES[n][4]})" for n in sorted(SOURCES))]
    out = Path(args.out).expanduser()
    _write(out, rows, header)
    print(f"[pi-multi] {len(rows)} rows -> {out}\n  {_summary(rows)}")


def cmd_loso(args) -> None:
    data = Path(args.data).expanduser()
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").split("\n")
            if line.strip() and not line.startswith("#")]
    train, test = loso_split(rows, args.hold_out)
    out_dir = Path(args.out_dir).expanduser()
    _write(out_dir / f"loso_{args.hold_out}_train.jsonl", train)
    _write(out_dir / f"loso_{args.hold_out}_test.jsonl", test)
    majority = max(sum(r["target"] for r in test), len(test) - sum(r["target"] for r in test)) / max(len(test), 1)
    print(f"[loso] hold out {args.hold_out}: train {len(train)} ({_summary(train)}) | "
          f"test {len(test)}, majority baseline {majority:.3f} -> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="multi-source prompt-injection data for LOSO")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the raw sources from the Hugging Face Hub")
    f.add_argument("--src", default="~/datasets/pi-multi")
    f.set_defaults(run=cmd_fetch)
    c = sub.add_parser("convert", help="raw sources -> one tagged, capped, balanced JSONL")
    c.add_argument("--src", default="~/datasets/pi-multi")
    c.add_argument("--out", default="~/datasets/pi-multi/pi_multi.jsonl")
    c.add_argument("--cap", type=int, default=DEFAULT_CAP, help="max rows per source")
    c.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(run=cmd_convert)
    s = sub.add_parser("loso", help="write train (all but one source) / test (held-out source)")
    s.add_argument("--data", default="~/datasets/pi-multi/pi_multi.jsonl")
    s.add_argument("--hold-out", required=True)
    s.add_argument("--out-dir", default="~/datasets/pi-multi/loso")
    s.set_defaults(run=cmd_loso)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
