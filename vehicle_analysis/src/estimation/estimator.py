"""Visible-data-only, outcome-blind geometry and pair-excluded aggregation.

No simulator input, counterfactual outcome, or unselected record enters this module.
The pair-exclusion principle is an application of P-LOOP (Wu & Gagnon-Bartsch).
"""
import numpy as np

SCALES=np.array([.2,.0980665,.0980665]*3)
METHODS=('raw','uge_p','raw_geometry','pca1','pca2','pca3','uncentered_pca','endpoint_pca')

def _regularized_inverse(gram, target_df=2.):
    eig,vec=np.linalg.eigh(gram)
    eig=np.maximum(eig,0.)
    if eig.size==0 or eig[-1]<1e-12:return np.zeros_like(gram),0.,0.
    floor=eig[-1]*1e-6
    if np.sum(eig/(eig+floor))<=target_df:lam=floor
    else:
        low,high=floor,eig[-1]*100
        for _ in range(55):
            mid=(low+high)/2
            if np.sum(eig/(eig+mid))>target_df:low=mid
            else:high=mid
        lam=high
    inv=(vec/(eig+lam))@vec.T
    return inv,float(lam),float(np.sum(eig/(eig+lam)))

def _demean(x,groups):
    ans=x.copy()
    for c in np.unique(groups):ans[groups==c]-=ans[groups==c].mean(axis=0)
    return ans

def geometry(E,contexts,method='uge_p'):
    """Returns W[i,j,e] and metadata; W is independent of outcomes/assignment.

    The correction for pair i is sum W[i,j,e] * observed_y[j,e].
    Both entries of W[i,i,:] are exactly zero.
    """
    E=np.asarray(E,float);contexts=np.asarray(contexts,int)
    if E.ndim!=3 or E.shape[1:]!=(2,9) or contexts.shape!=(len(E),):raise ValueError('Invalid shape')
    if not np.isfinite(E).all() or np.any((contexts<0)|(contexts>17)):raise ValueError('Invalid early features/context')
    if method not in METHODS:raise ValueError('Unknown method')
    p=len(E); W=np.zeros((p,p,2));meta=[]
    if method=='raw':return W,meta
    for region in range(3):
        ids=np.flatnonzero(contexts%3==region)
        if len(ids)<3:continue
        c=contexts[ids]; raw=E[ids].reshape(-1,9)/SCALES
        cr=np.repeat(c,2);centered=_demean(raw,cr)
        if method=='raw_geometry':
            scale=np.sqrt(np.mean(centered**2,axis=0))
            z=centered/np.maximum(scale,1e-8)
            k=9;explained=1.
        else:
            fit=raw-raw.mean(axis=0) if method=='uncentered_pca' else centered
            _,sv,vt=np.linalg.svd(fit,full_matrices=False)
            total=float(sv@sv)
            if total<1e-16:continue
            k=min(3,int(np.searchsorted(np.cumsum(sv**2)/total,.95)+1))
            if method in ('pca1','pca2','pca3'):k=int(method[-1])
            k=min(k,int(np.sum(sv>sv[0]*1e-7)))
            if not k:continue
            z=(centered@vt[:k].T)/(sv[:k]/np.sqrt(len(raw)))
            explained=float(np.sum(sv[:k]**2)/total)
        z=z.reshape(len(ids),2,-1)
        for local,i in enumerate(ids):
            keep=np.arange(len(ids))!=local
            trainids=ids[keep]
            delta=z[local,0]-z[local,1]
            if method=='endpoint_pca':
                train=z[keep].reshape(-1,z.shape[-1]);cg=np.repeat(c[keep],2)
            else:
                train=z[keep].mean(axis=1);cg=c[keep]
            xr=_demean(train,cg)
            inv,lam,edf=_regularized_inverse(xr.T@xr,2.)
            weights=delta@inv@xr.T
            if method=='endpoint_pca':W[i,trainids,:]=weights.reshape(-1,2)
            else:W[i,trainids,:]=weights[:,None]/2
            meta.append(dict(pair=int(i),region=region,components=k,explained=explained,lambda_=lam,edf=edf,weight_norm=float(np.linalg.norm(weights))))
    if not np.array_equal(W[np.arange(p),np.arange(p)],np.zeros((p,2))):raise AssertionError('Pair exclusion failed')
    return W,meta

def pair_weights(contexts):
    contexts=np.asarray(contexts,int);cs=np.unique(contexts)
    return np.array([1/(len(cs)*np.sum(contexts==c)) for c in contexts])

def estimate(E,observed_y,off_endpoint,contexts,method='uge_p',W=None,fixed_difference=None):
    y=np.asarray(observed_y,float);a=np.asarray(off_endpoint,int)
    if y.shape!=(len(E),2) or a.shape!=(len(E),) or not np.isfinite(y).all() or not np.isin(a,[0,1]).all():raise ValueError('Invalid observed record')
    if W is None:W,_=geometry(E,contexts,method)
    signs=1-2*a
    correction=np.einsum('ije,je->i',W,y)
    if fixed_difference is not None:correction+=np.asarray(fixed_difference)
    raw=signs*(y[:,0]-y[:,1]);z=raw-signs*correction
    return dict(estimate=float(pair_weights(contexts)@z),pair_contrasts=z,correction=correction)

def approximate_interval(z,contexts):
    """Context-t diagnostic only; dependencies may invalidate its coverage."""
    from scipy.stats import t
    cs=np.unique(contexts);variance=0.;df=0
    for c in cs:
        a=np.asarray(z)[contexts==c]
        if len(a)<2:return np.nan,np.nan
        variance+=np.var(a,ddof=1)/len(a)/len(cs)**2;df+=len(a)-1
    return float(t.ppf(.975,df)*np.sqrt(variance)),float(variance)
