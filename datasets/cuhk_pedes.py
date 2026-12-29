import numpy as np

def load(path,seeds,shape=(3386,1692)):
    with np.load(path,allow_pickle=False) as a:
        q,g=a['query_ids'],a['gallery_ids']
        b=a['B_scores']
        ls=[a[f'L_seed{s}'] for s in seeds]
        assert (len(q),len(g))==shape and all(x.shape==shape for x in [b]+ls)
        assert np.array_equal(g[a['source_indices']],q)
        return b,ls,q,g
