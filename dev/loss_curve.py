import sys, numpy as np
sys.path.insert(0, "23P-3007"); import transe as T
train, test, ents, _ = T.load_pack(".")
for seed in (0, 1, 2):
    m = T.train_model(train, ents, seed=seed, **T.CONFIG)
    L = np.array(m["loss_history"])
    print(f"seed {seed}: mean loss per 50 epochs:", [round(L[i:i+50].mean(),1) for i in range(0,400,50)],
          "| active-free epochs? min", round(L.min(),1), "at epoch", int(L.argmin())+1,
          "| |R| per relation:", np.linalg.norm(m["R"],axis=1).round(2))
