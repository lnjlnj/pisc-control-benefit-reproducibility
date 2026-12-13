"""Observed-only estimator API. No audit data, native solver, or forcing truth."""
from pathlib import Path
import argparse,json,sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'estimation'))
from estimator import geometry,pair_weights,SCALES,_demean,_regularized_inverse
from weights import armwise_weights,apply_weights

METHODS=('raw','uge_p','pca1','raw_geometry','uge_p_l1cap2','armwise_pca','armwise_raw')

def validate(packet):
    fields={'schema','E','observed_y','off_endpoint','contexts','input_blocks','provenance'}
    if set(packet)!=fields or packet['schema']!='PISC_MVC_P3_OBSERVED_V1':raise ValueError('Only registered actual-observation fields are accepted')
    E=np.asarray(packet['E'],float);y=np.asarray(packet['observed_y'],float);off=np.asarray(packet['off_endpoint']);cs=np.asarray(packet['contexts']);b=np.asarray(packet['input_blocks'])
    if E.shape!=(54,2,9) or y.shape!=(54,2) or off.shape!=(54,) or cs.shape!=(54,) or b.shape!=(54,):raise ValueError('Require 108 actual outcomes')
    if not np.isfinite(E).all() or not np.isfinite(y).all() or not np.isin(off,[0,1]).all():raise ValueError('Invalid values')
    if not np.isin(cs,np.arange(18)).all() or not np.isin(b,np.arange(6)).all():raise ValueError('Invalid context or input block')
    if len(set(zip(cs.tolist(),b.tolist())))!=54:raise ValueError('Duplicate input pair in packet')
    meta=packet['provenance']
    if set(meta)!={'controller','feature_layer','scope','held_vehicle','held_block','selection_directory','assignment_draw'}:raise ValueError('Invalid provenance')
    if meta['controller'] not in ('BPC','SMC','PIB'):raise ValueError('Unknown controller')
    if meta['feature_layer'] not in ('imu1','imu2','noise','short80','clock_forward','clock_reverse'):raise ValueError('Unknown feature layer')
    scope=meta['scope'];cs=cs.astype(int);b=b.astype(int);off=off.astype(int)
    if scope=='pooled':
        if meta['held_vehicle'] is not None or meta['held_block'] is not None or any(np.sum(cs==c)!=3 for c in range(18)):raise ValueError('Invalid pooled allocation')
        target=np.ones(54,bool)
    elif scope=='held_vehicle_and_input':
        hv=meta['held_vehicle'];hb=meta['held_block']
        if hv not in (0,1,2) or hb not in range(6):raise ValueError('Invalid held-out group')
        target=cs//6==hv
        if target.sum()!=6 or not (b[target]==hb).all() or np.any(b[~target]==hb):raise ValueError('Held-out input leakage')
        if any(np.sum(cs==c)!=(1 if c//6==hv else 4) for c in range(18)):raise ValueError('Require 96 source plus 12 target observations')
    else:raise ValueError('Unknown scope')
    return E,y,off,cs,b,target

def transfer_weights(E,cs,off,target,route):
    """Fit scaling, PCA, and arm responses using source vehicles/inputs only."""
    W=np.zeros((len(E),len(E),2));donor=~target
    for region in range(3):
        ids=np.flatnonzero(cs%3==region);train_local=donor[ids];raw=E[ids].reshape(-1,9)/SCALES
        centered=_demean(raw,np.repeat(cs[ids],2));fit=centered[np.repeat(train_local,2)]
        if route=='raw':z=centered/np.maximum(np.sqrt(np.mean(fit**2,axis=0)),1e-8)
        else:
            _,sv,vt=np.linalg.svd(fit,full_matrices=False)
            if sv@sv<1e-16:continue
            k=min(3,int(np.searchsorted(np.cumsum(sv**2)/(sv@sv),.95)+1),int(np.sum(sv>sv[0]*1e-7)))
            z=(centered@vt[:k].T)/(sv[:k]/np.sqrt(len(fit)))
        z=z.reshape(len(ids),2,-1);trainids=ids[train_local]
        for arm in (0,1):
            endpoint=off[trainids] if arm==0 else 1-off[trainids]
            x=z[train_local][np.arange(len(trainids)),endpoint];xr=_demean(x,cs[trainids]);inv,_,_=_regularized_inverse(xr.T@xr,2.)
            for local in np.flatnonzero(target[ids]):
                i=ids[local];W[i,trainids,endpoint]+=.5*((z[local,0]-z[local,1])@inv@xr.T)
    assert not W[:,target].any()
    return W

def weight_matrix(E,off,cs,method,target=None):
    if method not in METHODS:raise ValueError('Unknown method')
    if target is not None and not target.all():
        if method=='raw':return np.zeros((len(E),len(E),2))
        if method not in ('armwise_raw','armwise_pca'):raise ValueError('Unregistered transfer method')
        return transfer_weights(E,cs,off,target,method.split('_')[1])
    if method.startswith('armwise_'):return armwise_weights(E,cs,off,method.split('_')[1])
    W=geometry(E,cs,'uge_p' if method=='uge_p_l1cap2' else method)[0]
    if method=='uge_p_l1cap2':W*=np.minimum(1.,2/np.maximum(abs(W).sum(axis=(1,2)),1e-30))[:,None,None]
    return W

def evaluate(packet,method='armwise_raw'):
    E,y,off,cs,b,target=validate(packet);W=weight_matrix(E,off,cs,method,target)
    value=apply_weights(W,y,off,cs,targets=target)
    return dict(method=method,estimate_m=value,observed_records=108,source_response_training_records=96 if not target.all() else None,
        target_actual_records=int(target.sum()*2),ideal_paired_development_labels=0,scope=packet['provenance']['scope'],
        interpretation='Correction uses actual assigned outcomes; PCA representation alone is unsupervised. No deployment confidence interval is asserted.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('packet');ap.add_argument('--method',choices=METHODS,default='armwise_raw');a=ap.parse_args()
    print(json.dumps(evaluate(json.loads(Path(a.packet).read_text()),a.method),indent=2))
