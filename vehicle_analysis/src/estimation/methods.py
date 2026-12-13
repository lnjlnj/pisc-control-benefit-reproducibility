"""Observed-only wrappers; no path or audit-bank access is available here."""
import numpy as np
from estimator import geometry,estimate
from armwise import representation,estimate_armwise

METHODS=('raw','uge_p','pca1','raw_geometry','uge_p_l1cap2','armwise_pca','armwise_raw')
def prepare(E,cs,method):
    if method not in METHODS:raise ValueError(method)
    if method.startswith('armwise_'):
        return dict(blocks=representation(E,cs,'pca' if method.endswith('pca') else 'raw'))
    W,meta=geometry(E,cs,'uge_p' if method=='uge_p_l1cap2' else method)
    if method=='uge_p_l1cap2':
        norm=np.abs(W).sum(axis=(1,2));W=W*np.minimum(1.,2./np.maximum(norm,1e-30))[:,None,None]
    return dict(W=W,metadata=meta)
def predict(E,y,off,cs,method,prepared=None):
    if prepared is None:prepared=prepare(E,cs,method)
    if method.startswith('armwise_'):
        return estimate_armwise(E,y,off,cs,'pca' if method.endswith('pca') else 'raw',prepared['blocks'])
    return estimate(E,y,off,cs,W=prepared['W'])
