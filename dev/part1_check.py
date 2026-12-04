import numpy as np
L1 = lambda v: float(np.abs(v).sum())
# 1a
h, r = np.array([2,5]), np.array([-2,3])
cands = {"A":(2,4),"B":(2,7),"C":(1,11),"D":(-1,7),"E":(-2,5)}
dist = {k: L1(h+r-np.array(v)) for k,v in cands.items()}
def rank(target, ds):
    s = ds[target]
    better = sum(1 for k,v in ds.items() if k!=target and v<s)
    ties = sum(1 for k,v in ds.items() if k!=target and v==s)
    return 1+better+0.5*ties
print("h+r", h+r, dist, "raw", rank("B",dist),
      "filtered", rank("B",{k:v for k,v in dist.items() if k!="D"}))
# 1b
def step(h,r,t,tc,gamma,lr):
    g, gc = np.sign(h+r-t), np.sign(h+r-tc)
    loss = gamma + L1(h+r-t) - L1(h+r-tc)
    if loss <= 0: return h,r,t,tc
    return h-lr*(g-gc), r-lr*(g-gc), t+lr*g, tc-lr*gc
h,r,t,tc = map(lambda x: np.array(x,float), [(4,1),(1,1),(5,6),(5,3)])
d0,dc0 = L1(h+r-t), L1(h+r-tc)
print("before", d0, dc0, max(0,2+d0-dc0), "g", np.sign(h+r-t), "g'", np.sign(h+r-tc))
h2,r2,t2,tc2 = step(h,r,t,tc,2,0.5)
d1,dc1 = L1(h2+r2-t2), L1(h2+r2-tc2)
print("after", h2,r2,t2,tc2, d1, dc1, max(0,2+d1-dc1))
