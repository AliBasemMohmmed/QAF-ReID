from pathlib import Path
import numpy as np

def load_rstp(directory,seeds):
    directory=Path(directory)
    with np.load(directory/'B_test.npz',allow_pickle=False) as a:
        b,g=a['scores'],a['ids']
    ls=[]
    for seed in seeds:
        with np.load(directory/f'L_{seed}.npz',allow_pickle=False) as a:
            src=a['source']
            assert np.array_equal(a['ids'],g)
            assert np.array_equal(src,np.repeat(np.arange(1000),2))
            ls.append(a['scores'])
    assert len(g)==1000 and all(x.shape==(2000,1000) for x in [b]+ls)
    return b,ls,g[src],g
