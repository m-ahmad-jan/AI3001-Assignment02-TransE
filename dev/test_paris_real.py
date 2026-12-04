import sys, numpy as np
sys.path.insert(0, "23P-3007"); import transe as T
E = np.array([[1., 1], [2, 3], [3, 3]])   # Paris, France, Germany
R = np.array([[2., 1]])                   # capitalOf
i = lambda x: np.array([x])
E2, R2, loss = T.update_step(E, R, i(0), i(0), i(1), i(0), i(2), lr=0.5, margin=2)
d = lambda E, R, a, b: np.abs(E[a] + R[0] - E[b]).sum()
print("h", E2[0], "r", R2[0], "t", E2[1], "t'", E2[2])
print("loss", loss, "->", max(0, 2 + d(E2,R2,0,1) - d(E2,R2,0,2)))
# Part 1b through the real code too
E = np.array([[4., 1], [5, 6], [5, 3]]); R = np.array([[1., 1]])
E2, R2, loss = T.update_step(E, R, i(0), i(0), i(1), i(0), i(2), lr=0.5, margin=2)
print("1b:", E2[0], R2[0], E2[1], E2[2], "loss", loss, "->", 2 + d(E2,R2,0,1) - d(E2,R2,0,2))
