"""Executed-record-only estimates and interval application; no truth access."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor'))
from observed_estimate import weight_matrix

def observed_estimate(E,y,off,contexts,method='armwise_raw',W=None):
    if W is None:W=weight_matrix(E,off,contexts,method)
    a=1-2*off
    # y may contain independent controller columns, all sharing the same design.
    if y.ndim==2:y=y[...,None]
    prediction=np.einsum('ije,jec->ic',W,y)
    z=a[:,None]*(y[:,0]-y[:,1]-prediction)
    groups=np.unique(contexts)
    assert len(groups) in (6,18) and all(np.sum(contexts==c)==3 for c in groups)
    estimate=z.mean(axis=0)
    scale=np.sqrt(sum(np.var(z[contexts==c],axis=0,ddof=1)/3 for c in groups)/len(groups)**2)
    assert np.all(scale>0)
    return estimate,scale,W

def apply_calibration(estimate,scale,calibration):
    bias=np.asarray(calibration['bias_m']);lo=np.asarray(calibration['lower_score']);hi=np.asarray(calibration['upper_score'])
    return estimate-bias-scale*hi,estimate-bias-scale*lo

def diagnostic_interval(estimate,scale,df=36):
    half=t.ppf(.975,df)*scale
    return estimate-half,estimate+half
