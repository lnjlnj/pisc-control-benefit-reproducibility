"""Frozen-protocol evaluation; scoring truths never enter estimator functions."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, json, time
import numpy as np
import pandas as pd
from scipy.stats import norm, t
from replay_data import load_bank, draw, reference_target, ORIGINAL
from observed_intervals import observed_interval
from baseline_estimators import evaluate_baseline

ROOT=Path(__file__).resolve().parents[1]
SCENARIOS=['design','joint','clock','clock_interp','reference_bias','differential_reference','noise_x3','clock_drift']
METHODS=['raw','primary','common_slope','direct_difference','first_window','no_regional_normalization']
CONTROLLERS=['BPC','SMC','PIB']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(count, seed):
    paths=list((ROOT/'src').glob('*.py'))
    paths += list((ORIGINAL/'vendor').rglob('*.py'))
    paths += [ORIGINAL/'data'/n for n in ['reference_features.npz','early_samples_100hz.npz','trajectories_100hz.npz']]
    paths += [ORIGINAL/'protocol/analysis_plan.json']
    paths += [ORIGINAL/f'results/{s}/frozen_calibration.json' for s in ['rear','middle','front']]
    plan=dict(version=1,date='2026-12-04',count=count,seed=seed,phase=1,
        scopes=['rear','middle','front'],scenarios=SCENARIOS,baseline_scenarios=['design','joint'],methods=METHODS,
        interval='estimate +/- t(.975,12)*sqrt(Vbase+max(0,Kdouble))',
        labels='Finite-library computational validation; no new physical conditions.',
        no_calibration='New observed interval uses no truth, fitted bias, or empirical error quantiles.',
        physical_target='Shared reference error and assignment-linked features are stress cases, not covered by the design variance identity.',
        original_calibration='Frozen original joint constants applied without refitting to every stress scenario; design constants used only for design scenario.',
        stress_settings={'reference_bias':{'offset_m':.03,'heading_rad':.0006},'differential_reference_m':.03,
            'noise_scale':3.,'clock_drift':'0 to +4 ms over 0--160 ms; baseline unshifted; same sampled stream'},
        hashes={str(p):sha(p) for p in paths})
    target=ROOT/'protocol/observed_validation.json'
    if target.exists():
        if json.loads(target.read_text())!=plan:raise RuntimeError('Frozen protocol changed; create a new version rather than overwriting')
    else:target.write_text(json.dumps(plan,indent=2)+'\n')
    return plan


def one_scope(scope,count,seed):
    bank=load_bank();truth=reference_target(bank,scope)
    cal=json.loads((ORIGINAL/f'results/{scope}/frozen_calibration.json').read_text())['calibrations']
    ints=[];base=[];diag=[];start=time.perf_counter()
    for b in range(count):
        packets=draw(bank,scope,b,seed=seed,phase=1)
        for scenario in SCENARIOS:
            p=packets[scenario];a=observed_interval(**p)
            bb=a['variance_base'];se=np.sqrt(bb);v=a['estimate']
            cr=cal['design' if scenario=='design' else 'joint']['armwise_raw']
            rules={'double_exclusion_t':(a['lower'],a['upper']),
                'context_t_diagnostic':(v-t.ppf(.975,12)*se,v+t.ppf(.975,12)*se),
                'original_frozen_simulation_calibration':(v-np.array(cr['bias_m'])-se*np.array(cr['upper_score']),v-np.array(cr['bias_m'])-se*np.array(cr['lower_score']))}
            for rule,(lo,hi) in rules.items():
                for j,c in enumerate(CONTROLLERS):
                    ints.append(dict(scope=scope,scenario=scenario,rule=rule,replay=b,controller=c,
                        estimate_m=v[j],truth_m=truth[j],lower_m=lo[j],upper_m=hi[j],
                        covered=lo[j]<=truth[j]<=hi[j],signed_variance=a['variance_signed'][j],
                        base_variance=bb[j],covariance_correction=a['covariance_correction'][j]))
            if scenario in ['design','joint']:
                # Truth remains local to scoring. All methods see the same packet.
                rng=np.random.default_rng(np.random.SeedSequence([seed,1,b]))
                blocks=np.concatenate([rng.choice(6,3,replace=False) for _ in range(18)])
                cs=np.repeat(np.arange(18),3);mask=np.isin(cs,p['contexts'])
                q=bank[0][cs[mask],blocks[mask]]
                sk=(q[...,0,None]+q[...,1:])/2;dtrue=sk[:,0]-sk[:,1]
                for method in METHODS:
                    z=evaluate_baseline(**p,method=method)
                    for j,c in enumerate(CONTROLLERS):
                        base.append(dict(scope=scope,scenario=scenario,method=method,replay=b,controller=c,
                            estimate_m=z['estimate'][j],truth_m=truth[j]))
                        diag.append(dict(scope=scope,scenario=scenario,method=method,replay=b,controller=c,
                            mismatch_energy_m2=np.mean(dtrue[:,j]**2),
                            prediction_mse_m2=np.mean((dtrue[:,j]-z['correction'][:,j])**2),
                            correction_energy_m2=np.mean(z['correction'][:,j]**2)))
        if (b+1)%128==0:print(scope,b+1,count,'seconds',round(time.perf_counter()-start,1),flush=True)
    folder=ROOT/'results'/scope;folder.mkdir(exist_ok=True)
    pd.DataFrame(ints).to_csv(folder/'interval_replays.csv',index=False)
    pd.DataFrame(base).to_csv(folder/'baseline_replays.csv',index=False)
    pd.DataFrame(diag).to_csv(folder/'regional_diagnostics.csv',index=False)
    return dict(scope=scope,count=count,elapsed_s=time.perf_counter()-start)


def wilson(k,n):
    z=norm.ppf(.975);p=k/n;den=1+z*z/n
    return ((p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/den,
            (p+z*z/(2*n)+z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/den)


def summarize():
    df=pd.concat([pd.read_csv(ROOT/f'results/{s}/interval_replays.csv') for s in ['rear','middle','front']],ignore_index=True)
    rows=[]
    for keys,g in df.groupby(['scope','scenario','controller','rule'],sort=False):
        err=g.estimate_m-g.truth_m;lo,hi=wilson(int(g.covered.sum()),len(g))
        rows.append(dict(zip(['scope','scenario','controller','rule'],keys))|dict(n=len(g),bias_cm=100*err.mean(),
            rmse_cm=100*np.sqrt(np.mean(err**2)),coverage=g.covered.mean(),coverage_mc_low=lo,coverage_mc_high=hi,
            width_cm=100*(g.upper_m-g.lower_m).mean(),negative_signed_variance_fraction=(g.signed_variance<0).mean(),
            nonpositive_covariance_fraction=(g.covariance_correction<=0).mean()))
    pd.DataFrame(rows).to_csv(ROOT/'results/interval_summary.csv',index=False)
    b=pd.concat([pd.read_csv(ROOT/f'results/{s}/baseline_replays.csv') for s in ['rear','middle','front']],ignore_index=True)
    rows=[]
    for keys,g in b.groupby(['scope','scenario','controller','method'],sort=False):
        scope,scenario,c,method=keys
        raw=b[(b.scope==scope)&(b.scenario==scenario)&(b.controller==c)&(b.method=='raw')].sort_values('replay')
        g=g.sort_values('replay');err=g.estimate_m.to_numpy()-g.truth_m.to_numpy()
        re=raw.estimate_m.to_numpy()-raw.truth_m.to_numpy();delta=10000*(err**2-re**2);se=delta.std(ddof=1)/np.sqrt(len(delta))
        rows.append(dict(zip(['scope','scenario','controller','method'],keys))|dict(n=len(g),bias_cm=100*err.mean(),
            rmse_cm=100*np.sqrt(np.mean(err**2)),mse_difference_cm2=delta.mean(),mse_diff_mc_low=delta.mean()-1.96*se,mse_diff_mc_high=delta.mean()+1.96*se))
    pd.DataFrame(rows).to_csv(ROOT/'results/baseline_summary.csv',index=False)
    d=pd.concat([pd.read_csv(ROOT/f'results/{s}/regional_diagnostics.csv') for s in ['rear','middle','front']],ignore_index=True)
    d.groupby(['scope','scenario','controller','method'])[['mismatch_energy_m2','prediction_mse_m2','correction_energy_m2']].mean().to_csv(ROOT/'results/regional_summary.csv')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--count',type=int,default=1024);ap.add_argument('--seed',type=int,default=2026120401);a=ap.parse_args()
    freeze(a.count,a.seed)
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(one_scope,s,a.count,a.seed) for s in ['rear','middle','front']]
        timings=[j.result() for j in jobs]
    summarize();(ROOT/'results/runtime.json').write_text(json.dumps(timings,indent=2))
    print('COMPLETE',flush=True)
