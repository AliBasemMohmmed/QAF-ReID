import numpy as np
from .normalization import normalize
from .ranking_margin import top_gap

def weights(delta,c=.44,s=1):
    if not 0<=c<=1 or not np.isfinite(s):
        raise ValueError("Invalid gate")
    if c in (0,1) or s==0:
        return np.full(delta.shape,c)
    u=np.clip(np.log(c/(1-c))+s*delta,-40,40)
    return np.rint(100/(1+np.exp(-u)))/100

def fuse(b,l,c=.44,s=1):
    b,l=normalize(b),normalize(l)
    if b.shape!=l.shape:
        raise ValueError("Branch dimensions differ")
    w=weights(top_gap(l)-top_gap(b),c,s)
    return b*(1-w[:,None])+l*w[:,None],w
