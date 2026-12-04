import numpy as np
L1 = lambda v: float(np.abs(v).sum())
def step(h,r,t,tc,gamma,lr):
    g, gc = np.sign(h+r-t), np.sign(h+r-tc)
    if gamma + L1(h+r-t) - L1(h+r-tc) <= 0: return h,r,t,tc
    return h-lr*(g-gc), r-lr*(g-gc), t+lr*g, tc-lr*gc
h,r,t,tc = map(lambda x: np.array(x,float), [(1,1),(2,1),(2,3),(3,3)])
loss = lambda h,r,t,tc: max(0, 2 + L1(h+r-t) - L1(h+r-tc))
print("before d", L1(h+r-t), L1(h+r-tc), "loss", loss(h,r,t,tc))
h,r,t,tc = step(h,r,t,tc,2,0.5)
print("after", h, r, t, tc, "d", L1(h+r-t), L1(h+r-tc), "loss", loss(h,r,t,tc))
