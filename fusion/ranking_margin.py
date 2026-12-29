import numpy as np

def top_gap(x):
    top=np.partition(x,-10,axis=1)[:,-10:]
    peak=top.max(1)
    return peak-(top.sum(1)-peak)/9
