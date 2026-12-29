import numpy as np

def per_query(scores,q,g):
    order=np.argsort(-scores,axis=1,kind="stable")
    hit=g[order]==q[:,None]
    if not hit.any(1).all():
        raise ValueError("Missing target identity")
    ap=((hit.cumsum(1)/np.arange(1,len(g)+1))*hit).sum(1)/hit.sum(1)
    return np.column_stack([hit[:,:k].any(1) for k in (1,5,10)]+[ap])

def paired_ci(diff,q,n=10000,seed=20261201):
    rng=np.random.default_rng(seed)
    _,idx=np.unique(q,return_inverse=True)
    count=np.bincount(idx)
    sums=np.array([np.bincount(idx,weights=x) for x in diff.T])
    sample=rng.integers(len(count),size=(n,len(count)))
    return 100*np.percentile(sums[:,sample].sum(2)/count[sample].sum(1),[2.5,97.5],axis=1)
