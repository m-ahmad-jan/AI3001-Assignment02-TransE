import sys, numpy as np
sys.path.insert(0,"23P-3007"); import transe as T
train, test, ents, _ = T.load_pack(".")
known=set(train)|set(test); m=T.train_model(train, ents, seed=0, **T.CONFIG)
for r in T.RELATIONS:
    sub=[x for x in test if x[1]==r]; rk=np.array(T.filtered_ranks(m, sub, known, ents))
    print(f"{r:14s} n={len(sub):2d} tail-query MRR {np.mean(1/rk[0::2]):.3f}  head-query MRR {np.mean(1/rk[1::2]):.3f}")
