import numpy as np

def histogram(w):
    counts,edges=np.histogram(w,bins=10,range=(0,1))
    for edge,count in zip(edges,counts):
        print(f"{edge:.1f} |", "█"*int(40*count/max(counts)),count)
