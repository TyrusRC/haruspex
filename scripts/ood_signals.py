"""Compare escalation signals: which one separates wrong predictions from right ones?

For one adapter (or seed ensemble) and a set of labeled rows, every signal is a score
where higher = less trustworthy, and its AUROC is P(wrong row outscores a right row).
0.5 is chance. Signals:
  1-conf        one minus the top-1 confidence (the baseline the calibrator uses)
  novelty       1 - max cosine to a training row over hashed n-grams (the shipped gate)
  dis_tv/range/var   seed-ensemble disagreement (needs >= 2 members)
  knn           mean cosine distance to the k nearest TRAIN embeddings of the encoder
  maha          Mahalanobis distance to the TRAIN embeddings
The encoder embedding is the mean of the label embeddings the classifier head scores
(captured with a forward hook), taken under the first ensemble member.

  python scripts/ood_signals.py --model runs/sec-ens --train data/security_train.jsonl \\
      --eval indist=data/security_test.jsonl --eval shift=pi/deepset_test.jsonl

Rows are scored whole (no long-state windowing), so keep states short.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from haruspex.data import decision_text, gold_label, label_map, load_rows
from haruspex.model import Haruspex
from haruspex.ood import (auroc, embed, ensemble_disagreement, fit_mahalanobis, knn_distance,
                          mahalanobis_distance)
from haruspex.scorer import softmax


def encode(hx: Haruspex, rows: list[dict], temperature: float = 1.0):
    """-> (member probs [n, members, max_labels] zero-padded, embeddings [n, dim] under
    member 0, per-row label order). One scorer pass; the hook records each classifier call."""
    captured: list[np.ndarray] = []
    handle = hx.model.classifier.register_forward_pre_hook(
        lambda _m, args: captured.append(args[0].detach().float().mean(0).cpu().numpy()))
    try:
        logits = hx.scorer.logits([(label_map(r), decision_text(r)) for r in rows])
    finally:
        handle.remove()
    members = len(hx.scorer.members)
    emb = np.stack(captured[:len(rows)])           # member 0 runs first, in row order
    width = max(len(label_map(r)) for r in rows)
    probs = np.zeros((len(rows), members, width))
    labels = []
    for i, per_member in enumerate(logits):
        labels.append(list(per_member[0]))
        for m, lg in enumerate(per_member):
            probs[i, m, :len(lg)] = list(softmax(lg, temperature).values())
    return probs, emb, labels


def signals(probs, emb, labels, rows, train_emb, train_ngrams, k: int) -> tuple[dict, np.ndarray]:
    mean_p = probs.mean(1)
    pred = mean_p.argmax(1)
    wrong = np.array([labels[i][pred[i]] != gold_label(r) for i, r in enumerate(rows)])
    out = {"1-conf": 1.0 - mean_p.max(1),
           "novelty": 1.0 - (np.stack([embed(decision_text(r)) for r in rows]) @ train_ngrams.T).max(1),
           "knn": knn_distance(train_emb, emb, k)}
    mean, prec = fit_mahalanobis(train_emb)
    out["maha"] = mahalanobis_distance(emb, mean, prec)
    if probs.shape[1] > 1:
        for kind in ("tv", "range", "var"):
            out[f"dis_{kind}"] = ensemble_disagreement(probs, kind)
    return out, wrong


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="adapter or ensemble dir")
    ap.add_argument("--train", required=True, help="the adapter's TRAIN split (reference set)")
    ap.add_argument("--eval", action="append", required=True, metavar="NAME=PATH",
                    help="labeled rows to score; repeatable (e.g. an in-distribution and a shifted set)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", help="write the results as JSON here")
    args = ap.parse_args()

    hx = Haruspex.load(args.model)
    train_rows = load_rows(args.train)
    _, train_emb, _ = encode(hx, train_rows, args.temperature)
    train_ngrams = np.stack([embed(decision_text(r)) for r in train_rows])
    results = {}
    for spec in args.eval:
        name, _, path = spec.partition("=")
        rows = [r for r in load_rows(path) if gold_label(r) is not None]
        probs, emb, labels = encode(hx, rows, args.temperature)
        sig, wrong = signals(probs, emb, labels, rows, train_emb, train_ngrams, args.k)
        res = {"n": len(rows), "members": probs.shape[1], "accuracy": round(1 - wrong.mean(), 4),
               "n_wrong": int(wrong.sum()),
               "auroc": {k: round(auroc(v, wrong), 4) for k, v in sig.items()},
               "mean_by_outcome": {k: [round(float(v[~wrong].mean()), 4),
                                       round(float(v[wrong].mean()), 4) if wrong.any() else None]
                                   for k, v in sig.items()}}
        results[name] = res
        print(f"[{name}] n={res['n']} acc={res['accuracy']} wrong={res['n_wrong']} "
              f"members={res['members']}")
        for k, v in res["auroc"].items():
            print(f"   {k:<8} AUROC {v:.3f}   mean right/wrong {res['mean_by_outcome'][k]}")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
