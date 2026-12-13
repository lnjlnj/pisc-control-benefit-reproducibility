"""Tests of causal sample availability, regional isolation and interval arithmetic."""
import json
import numpy as np
from regional_evaluation import ROOT,GRID,window_matrix,one
from observed_interval import observed_estimate,apply_calibration

def main():
    with np.load(ROOT/'data/reference_features.npz') as z:Q,F=z['Q'],z['F']
    with np.load(ROOT/'data/early_samples_100hz.npz') as z:S=z['samples']
    with np.load(ROOT/'data/trajectories_100hz.npz') as z:xy=z['xy']
    plan=json.loads((ROOT/'protocol/analysis_plan.json').read_text())
    H=window_matrix(0.)
    assert np.allclose(H,window_matrix(0.,True),atol=1e-14)
    assert np.allclose(H@H.T,(np.eye(3)+np.ones((3,3)))/3)
    for shift in [-.002,0.,.002]:
        for interp in [False,True]:
            hh=window_matrix(shift,interp);assert np.allclose(hh.sum(axis=1),0)
            assert GRID[np.flatnonzero(abs(hh).sum(axis=0)>1e-12)].max()<.2
        # A linear signal has the same baseline-subtracted value under a common shift.
        assert np.allclose(window_matrix(shift,True)@GRID,H@GRID)
    # Regional fit is exactly the corresponding block of the full observed-only fit.
    rng=np.random.default_rng(44);cs=np.repeat(np.arange(18),3);bs=np.tile([0,2,5],18);off=rng.integers(0,2,len(cs))
    E=F[0,cs,bs]; q=Q[cs,bs];arms=np.where(np.arange(2)[None,:]==off[:,None],0,1)
    y=np.take_along_axis(q,arms[...,None],axis=-1)[...,0]
    for m in ['raw','armwise_raw']:
        W=observed_estimate(E,y,off,cs,m)[2]
        regional=[]
        for region in range(3):
            take=cs%3==region;est,scale,wr=observed_estimate(E[take],y[take],off[take],cs[take],m)
            assert np.allclose(wr,W[take][:,take],atol=1e-12)
            assert not W[take][:,~take].any()
            assert not wr[np.arange(18),np.arange(18)].any()
            regional.append(est)
        assert np.allclose(np.mean(regional,axis=0),observed_estimate(E,y,off,cs,m)[0])
    for b in [0,512]:
        for scope,contexts in plan['scopes'].items():
            ans=one(b,Q,S,xy,plan,contexts)
            assert all(np.isfinite(x).all() for x in ans)
            assert np.allclose(ans[2].sum(axis=2),ans[0]-ans[3])
    lo,hi=apply_calibration(np.array([12.]),np.array([1.]),dict(bias_m=[2.],lower_score=[-1.],upper_score=[1.]))
    assert (lo[0],hi[0])==(9,11)
    result=dict(nominal_rule_parity='passed',shared_baseline_covariance='passed',constant_offset_cancellation='passed',
        interpolation_affine_signal='passed',precontrol_sample_availability='passed',regional_estimator_isolation='passed',
        excluded_pair_outcomes='passed',regional_pooled_parity='passed',joint_error_identity='passed',interval_direction='passed')
    (ROOT/'results/contract_checks_regional.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
