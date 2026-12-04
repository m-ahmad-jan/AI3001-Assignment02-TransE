import sys, numpy as np
sys.path.insert(0, "23P-3007"); import transe as T
train, test, ents, _ = T.load_pack(".")
for lr in (0.01, 0.05):
    m = T.train_model(train, ents, seed=0, **dict(T.CONFIG, lr=lr))
    L = np.array(m["loss_history"])
    print(f"lr={lr}: loss per 50-epoch block", [round(L[i:i+50].mean()) for i in range(0,400,50)],
          "| |R|", np.linalg.norm(m["R"], axis=1).round(2))
