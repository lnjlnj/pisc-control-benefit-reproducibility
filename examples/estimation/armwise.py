"""Strong observed-only P-LOOP benchmark with separate-arm regularized regressions."""
import numpy as np
from estimator import SCALES,_demean,_regularized_inverse,pair_weights

def representation(E,cs,route='pca'):
    blocks=[]
    for region in range(3):
        ids=np.flatnonzero(cs%3==region)
        if len(ids)<3:continue
        raw=E[ids].reshape(-1,9)/SCALES;center=_demean(raw,np.repeat(cs[ids],2))
        if route=='raw':
            z=center/np.maximum(np.sqrt(np.mean(center**2,axis=0)),1e-8)
        else:
            _,sv,vt=np.linalg.svd(center,full_matrices=False)
            if sv@sv<1e-16:continue
            k=min(3,int(np.searchsorted(np.cumsum(sv**2)/(sv@sv),.95)+1),int(np.sum(sv>sv[0]*1e-7)))
            z=(center@vt[:k].T)/(sv[:k]/np.sqrt(len(raw)))
        blocks.append((ids,z.reshape(len(ids),2,-1)))
    return blocks

def estimate_armwise(E,y,off,cs,route='pca',blocks=None):
    if blocks is None:blocks=representation(E,cs,route)
    pred=np.zeros(len(E))
    for ids,z in blocks:
        for local,i in enumerate(ids):
            keep=np.arange(len(ids))!=local;trainids=ids[keep];delta=z[local,0]-z[local,1]
            for arm in [0,1]:
                endpoints=off[trainids] if arm==0 else 1-off[trainids]
                train=z[keep][np.arange(len(trainids)),endpoints];xr=_demean(train,cs[trainids]);inv,_,_=_regularized_inverse(xr.T@xr,2.)
                weights=delta@inv@xr.T
                pred[i]+=.5*float(weights@y[trainids,endpoints])
    A=1-2*off;z=A*(y[:,0]-y[:,1])-A*pred
    return dict(estimate=float(pair_weights(cs)@z),correction=pred,pair_contrasts=z)
