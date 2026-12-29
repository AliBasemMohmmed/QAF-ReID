import numpy as np
from .adaptive_fusion import weights
from .normalization import normalize
from .ranking_margin import top_gap
from evaluation.metrics import per_query

def calibrate(data,folds):
    """CUHK development only. Supply the original identity fold assignments."""
    b,ls,q,g=data
    folds=np.asarray(folds)
    if b.shape!=(3386,1692) or set(folds)!=set(range(5)):
        raise ValueError("Requires CUHK development and five folds")
    assert all(len(set(folds[q==i]))==1 for i in np.unique(q))
    b=normalize(b)
    ls=list(map(normalize,ls))
    delta=np.stack([top_gap(l)-top_gap(b) for l in ls])
    ap=np.array([[per_query((1-i/100)*b+(i/100)*l,q,g)[:,3] for i in range(101)] for l in ls])
    best={}
    for slope in (0,-.5,.5,-1,1,-2,2):
        for pct in range(101):
            w=np.rint(100*weights(delta,pct/100,slope)).astype(int)
            values=ap[np.arange(len(ls))[:,None],w,np.arange(len(q))].mean(0)
            for fold in range(6):
                score=values[folds!=fold].mean()
                for kind in (("constant","adaptive") if slope==0 else ("adaptive",)):
                    key=(kind,fold if fold<5 else "full")
                    if key not in best or score>best[key][0]:
                        best[key]=(float(score),pct/100,slope)
    return best
