"""Simulation-only generator and separate reference scoring interface.

The estimator receives only E/y/off/contexts. Complete branches are accessed
here to emulate executions, and by reference_target only for scoring.
"""
from pathlib import Path
import importlib.util
import json
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
ORIGINAL = PROJECT/'analysis/measurement/reproduction'
PLAN = json.loads((ORIGINAL/'protocol/analysis_plan.json').read_text())
GRID = np.arange(-10, 17)*.01


def window_matrix(shift=0., interpolate=False):
    if interpolate:
        def row(nodes):
            return np.stack([np.interp(np.asarray(nodes)+shift, GRID, np.eye(len(GRID))[:, j]) for j in range(len(GRID))], axis=1).mean(0)
        return np.stack([row(nodes)-row([-.03,-.02,-.01]) for nodes in [[.06,.07,.08],[.10,.11,.12],[.13,.14,.15]]])
    base = (GRID >= -.03+shift-1e-10)&(GRID <= -.003+shift+1e-10)
    rows=[]
    for end in [.08,.12,.15]:
        p=(GRID>=end-.02+shift-1e-10)&(GRID<=end+shift+1e-10)
        rows.append(p/p.sum()-base/base.sum())
    return np.array(rows)


def load_bank():
    with np.load(ORIGINAL/'data/reference_features.npz') as a: Q=a['Q']
    with np.load(ORIGINAL/'data/early_samples_100hz.npz') as a: S=a['samples']
    with np.load(ORIGINAL/'data/trajectories_100hz.npz') as a: xy=a['xy']
    return Q,S,xy


def reference_target(bank, scope):
    Q=bank[0][PLAN['scopes'][scope]]
    return (Q[...,0,None]-Q[...,1:]).mean(axis=(0,1,2))


def draw(bank, scope, index, seed=2026120401, phase=0):
    Q,S,xy=bank
    rng=np.random.default_rng(np.random.SeedSequence([seed,phase,index]))
    blocks=np.concatenate([rng.choice(6,3,replace=False) for _ in range(18)])
    full_cs=np.repeat(np.arange(18),3); off_all=rng.integers(0,2,54)
    noise_all=rng.normal(size=(54,2,27,3))*np.array(PLAN['imu']['channel_sd'])
    signs_all=rng.integers(0,2,(54,2))
    rp=PLAN['response'];bo=rng.normal(size=18)*rp['reference_offset_sd_m']; angle=rng.normal(size=18)*rp['reference_heading_sd_rad']
    eo=rng.normal(size=(54,2))*rp['execution_offset_sd_m']; en=rng.normal(size=(54,2,501))*rp['sample_lateral_noise_sd_m']
    mask=np.isin(full_cs,PLAN['scopes'][scope]); cs=full_cs[mask];bs=blocks[mask];off=off_all[mask]
    physical=S[cs,bs];noise=noise_all[mask];noisy=physical+noise;n=len(cs)
    def features(shift=0., interp=False, samples=None):
        return np.einsum('wt,petc->pewc',window_matrix(shift,interp),noisy if samples is None else samples).reshape(n,2,9)
    clean=features(samples=physical);normal=features();minus=features(-.002);plus=features(.002)
    isoff=np.arange(2)[None,:]==off[:,None]
    arms=[np.where(isoff,0,k) for k in [1,2,3]]
    q=Q[cs,bs]
    exact=np.stack([np.take_along_axis(q,a[...,None],axis=-1)[...,0] for a in arms],axis=-1)
    def responses(offset=0., angle_bias=0., multiplier=1., differential=0.):
        observed=[]
        for a in arms:
            pos=xy[cs[:,None],bs[:,None],np.arange(2)[None,:],a]
            th=multiplier*angle[cs,None,None]+angle_bias
            lateral=-pos[...,0]*np.sin(th)+pos[...,1]*np.cos(th)
            lateral+=multiplier*(bo[cs,None,None]+eo[mask,:,None]+en[mask])+offset+differential*np.where(isoff,1.,-1.)[...,None]
            observed.append(abs(lateral).max(axis=-1))
        return np.stack(observed,axis=-1)
    measured=responses()
    def packet(E,y):return dict(E=E,y=y,off=off,contexts=cs)
    packets={'design':packet(clean,exact),'joint':packet(normal,measured),
             'clock':packet(np.where(isoff[...,None],minus,plus),measured),
             'clock_interp':packet(np.where(isoff[...,None],features(-.002,True),features(.002,True)),measured),
             'reference_bias':packet(normal,responses(offset=.03,angle_bias=.0006)),
             'differential_reference':packet(normal,responses(differential=.03)),
             'noise_x3':packet(features(samples=physical+3*noise),responses(multiplier=3.))}
    # Preregistered sample-clock drift: 0 to 4 ms over 0--160 ms, retains baseline.
    warped=np.empty_like(noisy)
    for i in range(n):
        for ep in range(2):
            shifts=np.clip(GRID,0,.16)/.16*.004
            for ch in range(3):warped[i,ep,:,ch]=np.interp(GRID+shifts,GRID,noisy[i,ep,:,ch])
    packets['clock_drift']=packet(features(samples=warped),measured)
    return packets
