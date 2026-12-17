"""Novelty gate: abstain on inputs unlike anything the adapter was trained on.

The calibrator's risk guarantee holds only on data exchangeable with its calibration
split. A log format, product or question style the adapter never saw is exactly where
it fails silently — the encoder still returns a confident label. This gate catches that.

Score: cosine similarity of an input to its NEAREST training row, over hashed character
3/4-gram vectors (stable crc32 hashing, no fitted vocabulary). Conformal novelty test
(Bates et al. 2023): with similarities s_1..s_n of held-out in-distribution cal rows,
an input with similarity s has p = (1 + #{s_i <= s}) / (n + 1), and is novel when
p <= alpha. Guarantee on exchangeable data: P(an in-distribution input is flagged)
<= alpha. Nothing is promised about catching every shift — only about not crying wolf.

NOTE (ceilings + upgrade paths):
- Surface n-grams, not semantics: a paraphrase in a new format may pass, a familiar
  format with new content may not be flagged. Encoder embeddings are the upgrade, once
  gliner2 exposes a pooled representation cheaply.
- Brute-force nearest neighbour over every training row: O(n_train * DIM) per request,
  ~1 ms at a few thousand rows. Use an ANN index past ~100k rows.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

DIM = 2048


def embed(text: str) -> np.ndarray:
    """L2-normalised hashed char 3/4-gram counts."""
    t = " ".join(text.lower().split())
    v = np.zeros(DIM, dtype=np.float32)
    for n in (3, 4):
        for i in range(len(t) - n + 1):
            v[zlib.crc32(t[i:i + n].encode()) % DIM] += 1.0
    norm = float(np.linalg.norm(v))
    return v / norm if norm else v


class NoveltyGate:
    def __init__(self, train_vecs: np.ndarray, cal_scores, alpha: float = 0.01):
        self.train = np.asarray(train_vecs, dtype=np.float32)
        self.cal = np.sort(np.asarray(cal_scores, dtype=np.float64))
        self.alpha = alpha

    @classmethod
    def fit(cls, train_texts, cal_texts, alpha: float = 0.01) -> "NoveltyGate":
        train = np.stack([embed(t) for t in train_texts])
        gate = cls(train, [], alpha)
        gate.cal = np.sort([gate.similarity(t) for t in cal_texts])
        return gate

    def similarity(self, text: str) -> float:
        return float((self.train @ embed(text)).max()) if len(self.train) else 0.0

    def p_value(self, text: str) -> float:
        s = self.similarity(text)
        return (1 + int(np.searchsorted(self.cal, s, side="right"))) / (len(self.cal) + 1)

    def check(self, text: str) -> dict:
        p = self.p_value(text)
        return {"novel": p <= self.alpha, "novelty_p": round(p, 6)}

    # ---- persistence: vectors as float16 .npy, scores + alpha as JSON -----------

    def save(self, model_dir: str | Path) -> None:
        d = Path(model_dir)
        np.save(d / "ood_train.npy", self.train.astype(np.float16))
        (d / "ood.json").write_text(json.dumps(
            {"alpha": self.alpha, "dim": DIM, "cal_scores": [round(float(x), 6) for x in self.cal]}))

    @classmethod
    def load(cls, model_dir: str | Path) -> "NoveltyGate | None":
        d = Path(model_dir)
        if not (d / "ood.json").exists():
            return None
        meta = json.loads((d / "ood.json").read_text())
        if meta.get("dim") != DIM:
            raise ValueError(f"{d}/ood.json was fitted with dim {meta.get('dim')}, expected {DIM}")
        return cls(np.load(d / "ood_train.npy").astype(np.float32), meta["cal_scores"], meta["alpha"])


# ---- escalation signals: pure functions over arrays ------------------------------
# The novelty gate and top-1 confidence both fail to separate right from wrong answers
# on a shifted distribution (docs/benchmark.md, llm-v2). These are two further signals,
# each a score where HIGHER means "less trustworthy"; `auroc` measures how well a score
# ranks wrong predictions above correct ones.


def ensemble_disagreement(member_probs, kind: str = "tv") -> np.ndarray:
    """Seed-ensemble disagreement per item. member_probs: [n_items, n_members, n_labels]
    softmax probabilities. kind: "tv" = mean pairwise total variation between members,
    "range" = max - min of the mean-top label's probability, "var" = variance of it."""
    p = np.asarray(member_probs, dtype=np.float64)
    if p.ndim != 3:
        raise ValueError("member_probs must be [n_items, n_members, n_labels]")
    if kind == "tv":
        m = p.shape[1]
        if m < 2:
            return np.zeros(p.shape[0])
        tv = 0.5 * np.abs(p[:, :, None, :] - p[:, None, :, :]).sum(-1)    # [n, m, m]
        return tv.sum((1, 2)) / (m * (m - 1))
    top = p.mean(1).argmax(-1)
    q = np.take_along_axis(p, top[:, None, None], axis=2)[:, :, 0]         # [n, m]
    if kind == "range":
        return q.max(1) - q.min(1)
    if kind == "var":
        return q.var(1)
    raise ValueError(f"unknown disagreement kind {kind!r}")


def _unit(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1.0, n)


def knn_distance(train, queries, k: int = 5) -> np.ndarray:
    """Mean cosine distance from each query to its k nearest training embeddings."""
    t, q = _unit(train), _unit(queries)
    if len(t) == 0:
        raise ValueError("knn_distance needs at least one training embedding")
    d = 1.0 - q @ t.T
    k = min(k, d.shape[1])
    return np.sort(np.partition(d, k - 1, axis=1)[:, :k], axis=1).mean(1)


def fit_mahalanobis(train, shrinkage: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """(mean, precision) of the training embeddings. The covariance is shrunk toward a
    scaled identity so it stays invertible when n_train is below the embedding width."""
    x = np.asarray(train, dtype=np.float64)
    mean = x.mean(0)
    cov = np.cov(x - mean, rowvar=False) if len(x) > 1 else np.eye(x.shape[1])
    cov = np.atleast_2d(cov)
    cov = (1 - shrinkage) * cov + shrinkage * (np.trace(cov) / cov.shape[0]) * np.eye(cov.shape[0])
    return mean, np.linalg.pinv(cov)


def mahalanobis_distance(queries, mean, precision) -> np.ndarray:
    """Mahalanobis distance of each query to the fitted training distribution."""
    d = np.asarray(queries, dtype=np.float64) - mean
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, precision, d), 0.0))


def auroc(scores, is_positive) -> float:
    """P(a random positive outscores a random negative), ties counted half (Mann-Whitney).
    NaN when either class is empty."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(is_positive, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):                       # average ranks over tied scores
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main():
    import argparse

    from .data import decision_text, load_rows

    ap = argparse.ArgumentParser(description="Fit the novelty gate for an adapter dir")
    ap.add_argument("--model", required=True, help="adapter dir to write ood.json / ood_train.npy into")
    ap.add_argument("--train", required=True, help="the adapter's TRAIN split")
    ap.add_argument("--cal", required=True, help="held-out in-distribution split (e.g. the cal split)")
    ap.add_argument("--alpha", type=float, default=0.01,
                    help="max rate of flagging in-distribution inputs as novel")
    args = ap.parse_args()
    gate = NoveltyGate.fit([decision_text(r) for r in load_rows(args.train)],
                           [decision_text(r) for r in load_rows(args.cal)], args.alpha)
    gate.save(args.model)
    print(f"[ood] {len(gate.train)} train rows, {len(gate.cal)} cal scores, alpha={args.alpha} "
          f"-> {args.model}/ood.json")


if __name__ == "__main__":
    main()
