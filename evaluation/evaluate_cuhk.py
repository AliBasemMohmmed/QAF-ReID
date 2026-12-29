import numpy as np
from fusion.adaptive_fusion import fuse
from .metrics import per_query,paired_ci

def evaluate(b,ls,q,g,cfg):
    runs=[]
    for l in ls:
        fixed,_=fuse(b,l,cfg['constant'],0)
        adaptive,w=fuse(b,l,cfg['centre'],cfg['slope'])
        runs.append([per_query(x,q,g) for x in (b,l,fixed,adaptive)])
    means=np.mean(runs,axis=0)
    return 100*means.mean(1),paired_ci(means[3]-means[2],q),w
