"""Regional, observed-record-only replay; frozen calibration precedes validation."""
from pathlib import Path
import argparse, hashlib, json, time
from functools import lru_cache
import numpy as np
from scipy.stats import norm
from observed_interval import observed_estimate, diagnostic_interval, apply_calibration

ROOT=Path(__file__).resolve().parents[1]
GRID=np.arange(-10,17)*.01
METHODS=['raw','armwise_raw']; CONTROLLERS=['BPC','SMC','PIB']

def write(rel,obj):
    p=ROOT/rel; p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

@lru_cache(maxsize=12)
def window_matrix(shift,interpolate=False):
    if interpolate:
        # Each row of L maps a fixed node to its bracketing observed samples.
        def mean_row(nodes):
            L=np.array([np.interp(x+shift,GRID,np.eye(len(GRID))[:,j]) for x in nodes for j in range(len(GRID))]).reshape(len(nodes),len(GRID))
            return L.mean(axis=0)
        base=mean_row([-.03,-.02,-.01])
        return np.array([mean_row(nodes)-base for nodes in [[.06,.07,.08],[.10,.11,.12],[.13,.14,.15]]])
    base=(GRID>=-.03+shift-1e-10)&(GRID<=-.003+shift+1e-10)
    rows=[]
    for end in [.08,.12,.15]:
        post=(GRID>=end-.02+shift-1e-10)&(GRID<=end+shift+1e-10)
        rows.append(post/post.sum()-base/base.sum())
    return np.array(rows)

def fit_calibration(errors,scales):
    bias=errors.mean(axis=0); ordered=np.sort((errors-bias)/scales,axis=0); n=len(errors)
    ranks=[max(1,int(np.floor(.025*(n+1)))),min(n,int(np.ceil(.975*(n+1))))]
    return dict(bias_m=bias.tolist(),lower_score=ordered[ranks[0]-1].tolist(),upper_score=ordered[ranks[1]-1].tolist(),calibration_count=n,order_statistic_ranks=ranks)

def wilson(k,n):
    z=norm.ppf(.975);p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-half),float(center+half)]

def one(b,Q,samples,xy,plan,contexts):
    nc=plan['calibration_replays']; phase=int(b>=nc); index=b-phase*nc
    rng=np.random.default_rng(np.random.SeedSequence([plan['seed'],phase,index]))
    # Full-domain random draw schedule makes the regional comparisons paired.
    blocks=np.concatenate([rng.choice(6,3,replace=False) for c in range(18)])
    full_cs=np.repeat(np.arange(18),3); off_all=rng.integers(0,2,54)
    noise_all=rng.normal(size=(54,2,27,3))*np.array(plan['imu']['channel_sd'])
    signs_all=rng.integers(0,2,(54,2))
    rp=plan['response']; bo=rng.normal(size=18)*rp['reference_offset_sd_m']; angle=rng.normal(size=18)*rp['reference_heading_sd_rad']
    eo=rng.normal(size=(54,2))*rp['execution_offset_sd_m']; en=rng.normal(size=(54,2,501))*rp['sample_lateral_noise_sd_m']
    mask=np.isin(full_cs,contexts); cs=full_cs[mask]; bs=blocks[mask]; off=off_all[mask]; noise=noise_all[mask]; signs=signs_all[mask]
    n=len(cs); physical=samples[cs,bs]; noisy=physical+noise
    def features(shift,interp=False,clean=False):
        return np.einsum('wt,petc->pewc',window_matrix(shift,interp),physical if clean else noisy).reshape(n,2,9)
    clean=features(0.,clean=True); nominal=features(0.); minus=features(-.002); plus=features(.002)
    iminus=features(-.002,True); iplus=features(.002,True)
    isoff=(np.arange(2)[None,:]==off[:,None]); arm=[np.where(isoff,0,k) for k in [1,2,3]]
    q=Q[cs,bs]
    true_y=np.stack([np.take_along_axis(q,a[...,None],axis=-1)[...,0] for a in arm],axis=-1)
    observed=[]
    for a in arm:
        pos=xy[cs[:,None],bs[:,None],np.arange(2)[None,:],a]
        lateral=-pos[...,0]*np.sin(angle[cs,None,None])+pos[...,1]*np.cos(angle[cs,None,None])
        lateral+=bo[cs,None,None]+eo[mask,:,None]+en[mask]
        observed.append(abs(lateral).max(axis=-1))
    observed=np.stack(observed,axis=-1)
    representations={'design':clean,'imu':nominal,'response':clean,'joint':nominal,
        'timing':np.where(signs[...,None]==0,minus,plus),'clock':np.where(isoff[...,None],minus,plus),
        'timing_interp':np.where(signs[...,None]==0,iminus,iplus),'clock_interp':np.where(isoff[...,None],iminus,iplus)}
    truth=(Q[contexts,...,0,None]-Q[contexts,...,1:]).mean(axis=(0,1,2)); tauS=(q[...,0,None]-q[...,1:]).mean(axis=(0,1))
    estimates=[];scales=[];components=[];Ws={};clean_values={}
    for s in plan['scenarios']:
        E=representations[s]; y=true_y if s in ['design','imu'] else observed
        er=[];sr=[];cr=[]
        for m in METHODS:
            key=(id(E),m); est,scale,W=observed_estimate(E,y,off,cs,m,Ws.get(key));Ws[key]=W
            if s=='design':clean_values[m]=est
            exact=observed_estimate(E,true_y,off,cs,m,W)[0]
            comp=np.array([tauS-truth,clean_values[m]-tauS,exact-clean_values[m],est-exact])
            assert np.max(abs(comp.sum(axis=0)-(est-truth)))<1e-10
            er.append(est);sr.append(scale);cr.append(comp)
        estimates.append(er);scales.append(sr);components.append(cr)
    return np.array(estimates),np.array(scales),np.array(components),truth

def summarize(scope,est,scales,comp,truth,plan,cal):
    nc=plan['calibration_replays'];nt=plan['validation_replays'];errors=est-truth
    rows=[];budgets=[]
    for si,s in enumerate(plan['scenarios']):
        for mi,m in enumerate(METHODS):
            ee=errors[nc:,si,mi];v=est[nc:,si,mi];scale=scales[nc:,si,mi]
            intervals={'observable_t':diagnostic_interval(v,scale,df=12),'matched_calibration':apply_calibration(v,scale,cal[s][m])}
            if s in ['clock','clock_interp','timing','timing_interp']:
                intervals['aligned_calibration']=apply_calibration(v,scale,cal['joint'][m])
            for rule,(lo,hi) in intervals.items():
                bias=0 if rule=='observable_t' else np.asarray(cal['joint' if rule=='aligned_calibration' else s][m]['bias_m'])
                centered=ee-bias
                for j,c in enumerate(CONTROLLERS):
                    covered=(lo[:,j]<=truth[j])&(hi[:,j]>=truth[j]);width=hi[:,j]-lo[:,j]
                    rows.append(dict(scope=scope,scenario=s,method=m,controller=c,interval=rule,replays=nt,
                        reference_benefit_cm=float(100*truth[j]),rmse_cm=float(100*np.sqrt(np.mean(ee[:,j]**2))),
                        bias_cm=float(100*ee[:,j].mean()),bias_after_calibration_cm=float(100*centered[:,j].mean()),
                        coverage=float(covered.mean()),coverage_mc95=wilson(int(covered.sum()),nt),mean_width_cm=float(100*width.mean()),
                        lower_tail_miss_rate=float(np.mean(truth[j]<lo[:,j])),upper_tail_miss_rate=float(np.mean(truth[j]>hi[:,j])),
                        first_half_coverage=float(covered[:nt//2].mean()),second_half_coverage=float(covered[nt//2:].mean())))
            for j,c in enumerate(CONTROLLERS):
                cc=comp[nc:,si,mi,:,j];cov=np.cov(cc,rowvar=False,ddof=1);b=cc.mean(axis=0)
                assert abs(cov.sum()-np.var(ee[:,j],ddof=1))<1e-11
                assert abs(cov.sum()*(nt-1)/nt+b.sum()**2-np.mean(ee[:,j]**2))<1e-11
                budgets.append(dict(scope=scope,scenario=s,method=m,controller=c,names=['selection','clean_residual','auxiliary_increment','response_increment'],
                    component_bias_cm=(100*b).tolist(),covariance_cm2=(10000*cov).tolist(),component_variance_cm2=(10000*np.diag(cov)).tolist(),
                    twice_cross_covariance_cm2=float(10000*(cov.sum()-np.trace(cov))),total_variance_cm2=float(10000*cov.sum())))
    comparisons=[]
    for si,s in enumerate(plan['scenarios']):
        delta=10000*(errors[nc:,si,1]**2-errors[nc:,si,0]**2)
        for j,c in enumerate(CONTROLLERS):
            mean=delta[:,j].mean();se=delta[:,j].std(ddof=1)/np.sqrt(nt)
            comparisons.append(dict(scenario=s,controller=c,mse_difference_cm2=float(mean),paired_mc95_cm2=[float(mean-1.96*se),float(mean+1.96*se)]))
    write(f'results/{scope}/interval_validation.json',dict(status='COMPLETE',protocol=plan,scope=scope,rows=rows,paired_mse=comparisons))
    write(f'results/{scope}/source_decomposition.json',dict(rows=budgets))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scope',choices=['rear','middle','front'],default='rear');ap.add_argument('--count',type=int);a=ap.parse_args()
    plan=json.loads((ROOT/'protocol/analysis_plan.json').read_text());contexts=plan['scopes'][a.scope]
    with np.load(ROOT/'data/reference_features.npz') as z:Q=z['Q']
    with np.load(ROOT/'data/early_samples_100hz.npz') as z:S=z['samples']
    with np.load(ROOT/'data/trajectories_100hz.npz') as z:xy=z['xy']
    codehash=hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__),ROOT/'src/observed_interval.py',ROOT/'vendor/estimation/weights.py',ROOT/'protocol/analysis_plan.json',ROOT/'data/early_samples_100hz.npz'])).hexdigest()
    n=a.count or plan['calibration_replays']+plan['validation_replays'];nc=plan['calibration_replays']
    cache=ROOT/'data'/f'replays_{a.scope}';cache.mkdir(exist_ok=True);records=[];start=time.time()
    for b in range(n):
        p=cache/f'{b:04d}.npz'
        if p.exists():
            with np.load(p) as z:
                assert str(z['code_sha256'])==codehash
                ans=tuple(z[k] for k in ['estimate','scale','components','truth'])
        else:
            ans=one(b,Q,S,xy,plan,contexts)
            np.savez_compressed(p,estimate=ans[0],scale=ans[1],components=ans[2],truth=ans[3],code_sha256=codehash)
        records.append(ans)
        if b+1==nc:
            err=np.array([r[0] for r in records])-ans[3];sc=np.array([r[1] for r in records])
            cal={s:{m:fit_calibration(err[:,si,mi],sc[:,si,mi]) for mi,m in enumerate(METHODS)} for si,s in enumerate(plan['scenarios'])}
            write(f'results/{a.scope}/frozen_calibration.json',dict(code_sha256=codehash,calibrations=cal))
            print(a.scope,'CALIBRATION FROZEN BEFORE VALIDATION',flush=True)
        if (b+1)%128==0:print(a.scope,b+1,n,'elapsed',round(time.time()-start,1),flush=True)
    est=np.array([r[0] for r in records]);sc=np.array([r[1] for r in records]);comp=np.array([r[2] for r in records]);truth=records[0][3]
    np.savez_compressed(ROOT/'data'/f'validation_{a.scope}.npz',estimates=est,scales=sc,components=comp,truth=truth)
    if n==nc+plan['validation_replays']:
        summarize(a.scope,est,sc,comp,truth,plan,cal)
        print(a.scope,'COMPLETE',flush=True)

if __name__=='__main__':main()
