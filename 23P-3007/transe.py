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
    h, r, t = triple
    # (a) inverse / symmetric rule: (t, inv(r), h) is a training triple
    if r in INV and (t, INV[r], h) in train_set:
        return True
    # (b) composition: grandparentOf(h, t) if parentOf(h, m) and parentOf(m, t) are in train
    if r == "grandparentOf":
        for m in train_by_hr.get((h, "parentOf"), []):
            if (m, "parentOf", t) in train_set:
                return True
    return False


def rule_baseline_ranks(test, train, ents, known=None):
    """Rule-only baseline of Part 3.2. Return one rank per query: for each test triple, the tail query first
    and then the head query. Candidates a rule fires for score 1, all others 0; ties get the AVERAGE rank.
    known: triples to filter with (default train + test). Pass it explicitly when `test` is only a subset."""
    if known is None:
        known = set(train) | set(test)
    train_set = set(train)
    by_hr = {}
    for h, r, t in train:
        by_hr.setdefault((h, r), []).append(t)

    def rank_of(target, score_of, is_known):
        # score_of(e): 1 if a rule produces the candidate, else 0 (HIGHER is better here)
        s_target = score_of(target)
        better = tied = 0
        for e in ents:
            if e == target or is_known(e):         # skip the target and other known true answers
                continue
            s = score_of(e)
            if s > s_target:
                better += 1
            elif s == s_target:
                tied += 1
        return 1 + better + 0.5 * tied

    ranks = []
    for h, r, t in test:
        # tail query (h, r, ?): is (h, r, e) derivable?
        ranks.append(rank_of(t, lambda e: int(is_derivable((h, r, e), train_set, by_hr)),
                             lambda e: (h, r, e) in known))
        # head query (?, r, t): is (e, r, t) derivable? (for grandparentOf this is the
        # reversed chain: e parentOf m, m parentOf t)
        ranks.append(rank_of(h, lambda e: int(is_derivable((e, r, t), train_set, by_hr)),
                             lambda e: (e, r, t) in known))
    return [float(x) for x in ranks]


# ------------------------------------------------------------------ TODO 2: the model
def update_step(E, R, h, r, t, h_neg, t_neg, lr, margin):
    """One margin-loss update (rule from Part 1b) for a batch of index arrays.
    Every change is computed from the OLD E and R, and only then applied.
    Returns the new E, new R and the summed loss of the batch (before the update)."""
    diff_pos = E[h] + R[r] - E[t]                  # h + r - t
    diff_neg = E[h_neg] + R[r] - E[t_neg]          # h' + r - t'
    loss = margin + np.abs(diff_pos).sum(axis=1) - np.abs(diff_neg).sum(axis=1)
    active = loss > 0                              # skip triples whose loss is 0
    if not active.any():
        return E, R, 0.0

    g = np.sign(diff_pos[active])                  # sign(h + r - t), sign(0) = 0
    g_neg = np.sign(diff_neg[active])              # sign(h' + r - t')

    # Collect every change first, then apply them all at once.
    # (np.add.at adds correctly when the same entity appears twice in a batch.)
    dE = np.zeros_like(E)
    dR = np.zeros_like(R)
    np.add.at(dE, h[active], -lr * g)              # h  <- h  - lr*g
    np.add.at(dE, t[active], +lr * g)              # t  <- t  + lr*g
    np.add.at(dE, h_neg[active], +lr * g_neg)      # h' <- h' + lr*g'
    np.add.at(dE, t_neg[active], -lr * g_neg)      # t' <- t' - lr*g'
    np.add.at(dR, r[active], -lr * (g - g_neg))    # r  <- r  - lr*(g - g')
    return E + dE, R + dR, float(loss[active].sum())


def train_model(train, ents, dim, epochs, lr, margin, seed):
    """Train TransE from scratch with numpy and return whatever object your ranking function needs
    (e.g. a dict with the entity matrix E, relation matrix R and the index maps).
    Follow the training recipe in the handout (Part 2). Use np.random.default_rng(seed)."""
    rng = np.random.default_rng(seed)

    # Give every entity and relation a number (row index in the matrices).
    ent_id = {e: i for i, e in enumerate(ents)}
    rel_id = {r: i for i, r in enumerate(RELATIONS)}
    triples = np.array([[ent_id[h], rel_id[r], ent_id[t]] for h, r, t in train])

    # Initialisation: uniform in [-b, b], then every row scaled to length 1 (once).
    b = 6 / np.sqrt(dim)
    E = rng.uniform(-b, b, size=(len(ents), dim))
    R = rng.uniform(-b, b, size=(len(RELATIONS), dim))
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    R = R / np.linalg.norm(R, axis=1, keepdims=True)

    batch_size = 64
    loss_history = []
    for epoch in range(epochs):
        order = rng.permutation(len(triples))          # shuffle the training triples
        epoch_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch = triples[order[start:start + batch_size]]
            h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]

            # Negative sampling: corrupt the head or the tail (50/50) with a random entity.
            corrupt_head = rng.random(len(batch)) < 0.5
            random_ent = rng.integers(0, len(ents), size=len(batch))
            h_neg = np.where(corrupt_head, random_ent, h)
            t_neg = np.where(corrupt_head, t, random_ent)

            E, R, batch_loss = update_step(E, R, h, r, t, h_neg, t_neg, lr, margin)
            epoch_loss += batch_loss

            # After every batch: entity vectors back to length 1 (relations are left alone).
            E = E / np.linalg.norm(E, axis=1, keepdims=True)
        loss_history.append(epoch_loss)

    return {"E": E, "R": R, "ent_id": ent_id, "rel_id": rel_id, "loss_history": loss_history}


def filtered_ranks(model, queries, known, ents):
    """Filtered ranks of Part 2.4 for a list of test triples. Return one rank per query: for each triple the
    tail query first, then the head query. Remove every OTHER known true answer from the candidates (known =
    train + test as a set of triples); ties get the AVERAGE rank (1 + #strictly better + 0.5 * #tied others)."""
    E, R, ent_id, rel_id = model["E"], model["R"], model["ent_id"], model["rel_id"]

    # For fast filtering: all known tails of (h, r) and all known heads of (r, t).
    known_tails, known_heads = {}, {}
    for h, r, t in known:
        known_tails.setdefault((h, r), set()).add(t)
        known_heads.setdefault((r, t), set()).add(h)

    def average_rank(scores, target, other_true):
        keep = np.ones(len(ents), dtype=bool)
        for e in other_true:                       # remove every OTHER known true answer
            if e != target:
                keep[ent_id[e]] = False
        keep[ent_id[target]] = False               # the target is compared separately
        s_target = scores[ent_id[target]]
        others = scores[keep]
        return 1 + np.sum(others < s_target) + 0.5 * np.sum(others == s_target)

    ranks = []
    for h, r, t in queries:
        hv, rv, tv = E[ent_id[h]], R[rel_id[r]], E[ent_id[t]]
        tail_scores = np.abs(hv + rv - E).sum(axis=1)   # (h, r, ?) every entity as tail
        ranks.append(average_rank(tail_scores, t, known_tails[(h, r)]))
        head_scores = np.abs(E + rv - tv).sum(axis=1)   # (?, r, t) every entity as head
        ranks.append(average_rank(head_scores, h, known_heads[(r, t)]))
    return [float(x) for x in ranks]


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
