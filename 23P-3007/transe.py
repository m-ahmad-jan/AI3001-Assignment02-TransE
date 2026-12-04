#!/usr/bin/env python3
"""
transe.py -- STARTER for "Break TransE on Your Own Graph".

Run:  python transe.py --pack path/to/YOUR_PACK --seed 0 --out results.json

Fill in every function marked TODO. Do not change the command line or the layout of results.json:
the instructor's checker re-runs this file on your pack and compares the numbers.
Allowed libraries: numpy and the Python standard library only (no PyKEEN, no torch).
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np

RELATIONS = ["spouseOf", "parentOf", "childOf", "grandparentOf", "livesIn", "hasResident"]
# Inverse (or symmetric) partner of a relation; used by the rule baseline and the leakage test.
INV = {"spouseOf": "spouseOf", "parentOf": "childOf", "childOf": "parentOf",
       "livesIn": "hasResident", "hasResident": "livesIn"}

# Default settings: results.json is produced with these (change them only in your sensitivity study).
CONFIG = dict(dim=50, epochs=400, lr=0.01, margin=2.0)


# ------------------------------------------------------------------ provided: data and metrics
def load_pack(pack_dir):
    d = Path(pack_dir)
    read = lambda f: [tuple(line.split("\t")) for line in (d / "data" / f).read_text(encoding="utf-8").splitlines()]
    train, test = read("train.tsv"), read("test.tsv")
    ents = (d / "data/entities.txt").read_text(encoding="utf-8").split()
    pack_id = (d / "pack_id.txt").read_text().strip()
    return train, test, ents, pack_id


def summarise(ranks):
    """ranks: list of (possibly fractional) ranks. Returns the four metrics used in the assignment."""
    r = np.asarray(ranks, dtype=float)
    return {"MRR": float((1 / r).mean()), "H1": float((r <= 1).mean()),
            "H3": float((r <= 3).mean()), "MR": float(r.mean())}


# ------------------------------------------------------------------ TODO 1: rules and the clean test set
def is_derivable(triple, train_set, train_by_hr):
    """True if the test triple can be obtained from TRAIN by one of the rules in the handout (Part 3.1)."""
    raise NotImplementedError


def rule_baseline_ranks(test, train, ents):
    """Rule-only baseline of Part 3.2. Return one rank per query: for each test triple, the tail query first
    and then the head query. Candidates a rule fires for score 1, all others 0; ties get the AVERAGE rank."""
    raise NotImplementedError


# ------------------------------------------------------------------ TODO 2: the model
def train_model(train, ents, dim, epochs, lr, margin, seed):
    """Train TransE from scratch with numpy and return whatever object your ranking function needs
    (e.g. a dict with the entity matrix E, relation matrix R and the index maps).
    Follow the training recipe in the handout (Part 2). Use np.random.default_rng(seed)."""
    raise NotImplementedError


def filtered_ranks(model, queries, known, ents):
    """Filtered ranks of Part 2.4 for a list of test triples. Return one rank per query: for each triple the
    tail query first, then the head query. Remove every OTHER known true answer from the candidates (known =
    train + test as a set of triples); ties get the AVERAGE rank (1 + #strictly better + 0.5 * #tied others)."""
    raise NotImplementedError


# ------------------------------------------------------------------ provided: orchestration
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()

    train, test, ents, pack_id = load_pack(a.pack)
    known = set(train) | set(test)
    train_set = set(train)
    by_hr = {}
    for h, r, t in train:
        by_hr.setdefault((h, r), []).append(t)
    clean = [x for x in test if not is_derivable(x, train_set, by_hr)]

    model = train_model(train, ents, seed=a.seed, **CONFIG)
    per = {}
    for r in RELATIONS:
        sub = [x for x in test if x[1] == r]
        per[r] = summarise(filtered_ranks(model, sub, known, ents))["MRR"] if sub else None
    out = {"pack_id": pack_id, "seed": a.seed, "n_test": len(test), "n_clean_test": len(clean),
           "rule_baseline": {"all": summarise(rule_baseline_ranks(test, train, ents))},
           "transe": {"config": CONFIG, "all": summarise(filtered_ranks(model, test, known, ents)),
                      "clean": summarise(filtered_ranks(model, clean, known, ents)) if clean else None,
                      "by_relation": per}}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "seed"}, indent=1)[:1500])


if __name__ == "__main__":
    main()
