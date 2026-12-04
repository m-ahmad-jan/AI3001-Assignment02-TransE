import sys, time, numpy as np
sys.path.insert(0, "23P-3007")
import transe as T

train, test, ents, pid = T.load_pack(".")
from collections import Counter
print("1. counts:", len(train), len(test), len(ents), pid, dict(Counter(r for _, r, _ in train)))

# 8/9. ranking on a hand-made tiny model (ties + filtering)
ents_toy = ["a", "b", "c", "d"]
toy = {"E": np.array([[0.], [1.], [1.], [3.]]), "R": np.zeros((6, 1)),
       "ent_id": {e: i for i, e in enumerate(ents_toy)}, "rel_id": {r: i for i, r in enumerate(T.RELATIONS)}}
# query (a, spouseOf, b): tail scores |0-x| = a0 b1 c1 d3. a is better than b, c ties b.
print("8/9. toy raw rank (expect 1+1+0.5=2.5):", T.filtered_ranks(toy, [("a","spouseOf","b")], {("a","spouseOf","b")}, ents_toy)[0])
print("     toy filtered, a and c known (expect 1):", T.filtered_ranks(toy, [("a","spouseOf","b")],
      {("a","spouseOf","b"),("a","spouseOf","a"),("a","spouseOf","c")}, ents_toy)[0])

t0 = time.time()
m = T.train_model(train, ents, seed=0, **T.CONFIG)
print(f"training time {time.time()-t0:.1f}s")
L = m["loss_history"]
print("6. loss epochs 1,10,50,100,200,400:", [round(L[i],1) for i in (0,9,49,99,199,399)])
print("7. entity norms min/max:", np.linalg.norm(m["E"],axis=1).min().round(6), np.linalg.norm(m["E"],axis=1).max().round(6))

E, R, ei, ri = m["E"], m["R"], m["ent_id"], m["rel_id"]
idx = np.array([[ei[h], ri[r], ei[t]] for h, r, t in train])
pos = np.abs(E[idx[:,0]] + R[idx[:,1]] - E[idx[:,2]]).sum(1).mean()
rng = np.random.default_rng(123)
neg = np.abs(E[idx[:,0]] + R[idx[:,1]] - E[rng.integers(0,len(ents),len(idx))]).sum(1).mean()
print(f"5. avg d true train = {pos:.3f}   avg d random corrupted = {neg:.3f}")

known = set(train) | set(test)
ranks = T.filtered_ranks(m, test, known, ents)
print("10. number of queries:", len(ranks), "| metrics:", {k: round(v,4) for k,v in T.summarise(ranks).items()})
m2 = T.train_model(train, ents, seed=0, **T.CONFIG)
print("11. same seed identical:", np.array_equal(m["E"], m2["E"]) and np.array_equal(m["R"], m2["R"]))
