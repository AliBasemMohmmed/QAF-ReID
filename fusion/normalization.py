import numpy as np

def normalize(x):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or x.shape[1]<10 or not np.isfinite(x).all():
        raise ValueError("Expected finite queries x gallery, at least ten candidates")
    return (x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-8)
