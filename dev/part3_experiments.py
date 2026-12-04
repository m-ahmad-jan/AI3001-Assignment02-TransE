"""Part 3 numbers that results.json does not hold: leakage breakdown, rule baseline on the
clean set, the three tuning runs, and a seed-stability check. Run from the repo root."""
import sys, numpy as np
from collections import Counter
sys.path.insert(0, "23P-3007"); import transe as T

train, test, ents, pid = T.load_pack(".")
known = set(train) | set(test); train_set = set(train)
by_hr = {}
for h, r, t in train: by_hr.setdefault((h, r), []).append(t)

# --- rule tests on a hand-made graph
toy = [("a","parentOf","b"), ("b","parentOf","c"), ("x","spouseOf","y"), ("p","livesIn","Q")]
ts, tb = set(toy), {}
for h, r, t in toy: tb.setdefault((h, r), []).append(t)
checks = [(("b","childOf","a"), True), (("y","spouseOf","x"), True), (("Q","hasResident","p"), True),
          (("a","grandparentOf","c"), True), (("c","grandparentOf","a"), False), (("a","childOf","b"), False)]
print("rule tests pass:", all(T.is_derivable(x, ts, tb) == want for x, want in checks))

# --- 3.1 leakage
der = [x for x in test if T.is_derivable(x, train_set, by_hr)]
clean = [x for x in test if x not in set(der)]
print(f"\nderivable {len(der)}/{len(test)} = {len(der)/len(test):.1%}   clean set = {len(clean)}")
tc, dc = Counter(r for _, r, _ in test), Counter(r for _, r, _ in der)
print("per relation (derivable / test):", {r: f"{dc[r]}/{tc[r]}" for r in T.RELATIONS})

# --- Table 2
m = T.train_model(train, ents, seed=0, **T.CONFIG)
fmt = lambda d: f"MRR {d['MRR']:.3f}  H@1 {d['H1']:.3f}  H@3 {d['H3']:.3f}"
print("\nTable 2")
print("rule   full :", fmt(T.summarise(T.rule_baseline_ranks(test, train, ents))))
print("rule   clean:", fmt(T.summarise(T.rule_baseline_ranks(clean, train, ents, known=known))))
print("TransE full :", fmt(T.summarise(T.filtered_ranks(m, test, known, ents))))
print("TransE clean:", fmt(T.summarise(T.filtered_ranks(m, clean, known, ents))))

# --- 3.4 tuning
print("\nTuning (seed 0, full-test MRR)")
res = {}
for lr, mg in [(0.05, 2.0), (0.01, 1.0), (0.01, 2.0)]:
    cfg = dict(T.CONFIG, lr=lr, margin=mg)
    res[(lr, mg)] = T.summarise(T.filtered_ranks(T.train_model(train, ents, seed=0, **cfg), test, known, ents))["MRR"]
    print(f"  lr={lr}, margin={mg}: MRR {res[(lr, mg)]:.4f}")
print(f"  gap best - worst = {max(res.values()) - min(res.values()):.4f}")

# --- extra: same default config, different seeds (for the 'trust' question)
mrrs = [T.summarise(T.filtered_ranks(T.train_model(train, ents, seed=s, **T.CONFIG), test, known, ents))["MRR"]
        for s in range(5)]
print("\nDefault config, seeds 0-4 MRR:", [round(x, 4) for x in mrrs], f"range {max(mrrs)-min(mrrs):.4f}")
for lr, mg in [(0.05, 2.0), (0.01, 1.0)]:
    v = [T.summarise(T.filtered_ranks(T.train_model(train, ents, seed=s, **dict(T.CONFIG, lr=lr, margin=mg)),
         test, known, ents))["MRR"] for s in range(5)]
    print(f"lr={lr}, margin={mg}, seeds 0-4:", [round(x, 4) for x in v])
