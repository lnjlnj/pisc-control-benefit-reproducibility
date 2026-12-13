"""Audit-side utilities. Observed estimators must never import this module."""
import json, numpy as np
from project import ROOT,VEHICLES,CONTROLLERS,read,write,sha,now

LEVELS=('low','mid','high')
LAYERS=('imu1','imu2','noise','clock_plus','clock_minus','short80')
BANKS=('randomized','axes','absolute','tires','numerical')

def check_analysis_seal():
    s=read('protocol/analysis_seal.json')
    for rel,digest in s['files'].items():assert sha(ROOT/rel)==digest,rel
    return sha(ROOT/'protocol/analysis_seal.json')

def load_bank(bank):
    s=read(f'protocol/{bank}_status.json');assert s['status']=='COMPLETE',bank+' native bank incomplete'
    rows=read(f'data/audit/{bank}_outcomes.json');assert len(rows)==s['total'],bank+' extraction incomplete'
    return rows

def primary():
    rows=load_bank('randomized');Q=np.full((3,18,6,2,4),np.nan);E=np.full((6,3,18,6,2,9),np.nan)
    slots={cid:(LEVELS.index(p['level']),p['context'],p['block'],e) for p in read('data/pairs.json') for e,cid in enumerate(p['endpoints'])}
    seen=set()
    for r in rows:
        idx=slots[r['collision_id']];arm=CONTROLLERS.index(r['controller']);assert (*idx,arm) not in seen;seen.add((*idx,arm));Q[(*idx,arm)]=r['Q_m']
        if arm==0:
            for k,layer in enumerate(LAYERS):E[(k,*idx)]=r['features'][layer]
    assert np.isfinite(Q).all() and np.isfinite(E).all()
    for r in rows:
        idx=slots[r['collision_id']]
        for k,layer in enumerate(LAYERS):assert np.array_equal(E[(k,*idx)],r['features'][layer])
    return Q,E

def summary_draws(errors):
    x=np.asarray(errors,float);assert x.ndim==2
    losses=np.mean(x*x,axis=1);means=np.mean(x,axis=1)
    mse=float(losses.mean());se=float(losses.std(ddof=1)/np.sqrt(len(losses)));rmse=np.sqrt(mse)
    return dict(mse_m2=mse,mse_mcse_m2=se,rmse_cm=100*float(rmse),bias_cm=100*float(means.mean()),
        mse_mc95_m2=[max(0,mse-1.96*se),mse+1.96*se],bias_mcse_cm=100*float(means.std(ddof=1)/np.sqrt(len(means))),
        interpretation='Monte Carlo uncertainty conditional on this simulated library; not a deployment confidence interval or real-world incidence estimate.')
