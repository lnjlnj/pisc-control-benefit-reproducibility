"""Frozen additional published PFE comparator, separate from active runners."""
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
import pandas as pd
from published_pfe import evaluate_pfe, RELATIVE_CUTOFF, ESTIMABILITY_TOLERANCE
from replay_data import load_bank, draw, reference_target, ORIGINAL

ROOT=Path(__file__).resolve().parents[1]


def freeze_sources(plan):
    assert plan['svd']['relative_cutoff']==RELATIVE_CUTOFF
    assert plan['svd']['intercept_estimability_tolerance']==ESTIMABILITY_TOLERANCE
    paths=[ROOT/'protocol/pfe_extension.json',ROOT/'protocol/observed_validation.json']
    paths += [ROOT/'src'/n for n in ['published_pfe.py','check_published_pfe.py','run_pfe_validation.py','replay_data.py']]
    paths += [ORIGINAL/'data'/n for n in ['reference_features.npz','early_samples_100hz.npz','trajectories_100hz.npz']]
    manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    p=ROOT/'protocol/pfe_extension_hashes.json'
    if p.exists():
        if json.loads(p.read_text())!=manifest:raise RuntimeError('Frozen PFE implementation/input changed')
    else:p.write_text(json.dumps(manifest,indent=2)+'\n')


def summarize():
    df=pd.read_csv(ROOT/'results/pfe_replays.csv');rows=[]
    keys=['scope','scenario','controller']
    for group,g in df.groupby(keys,sort=False):
        valid=g[g.identified & g.estimate_m.notna()];err=valid.estimate_m-valid.truth_m
        complete=len(valid)==len(g)
        rows.append(dict(zip(keys,group))|dict(method='published_pfe',n_attempted=len(g),n_identified=len(valid),
            unidentified_count=len(g)-len(valid),rank_min=int(g['rank'].min()),rank_max=int(g['rank'].max()),
            full_rank_fraction=float((g['rank']==10).mean()),condition_max=float(g.condition.max()),
            condition_median=float(g.condition.median()),retained_condition_max=float(g.retained_condition.max()),
            bias_cm=float(100*err.mean()) if complete else np.nan,
            rmse_cm=float(100*np.sqrt(np.mean(err**2))) if complete else np.nan,
            identified_only_rmse_cm=float(100*np.sqrt(np.mean(err**2))) if len(valid) else np.nan,
            abs_error_p99_cm=float(100*np.quantile(abs(err),.99)) if len(valid) else np.nan,
            abs_error_max_cm=float(100*np.max(abs(err))) if len(valid) else np.nan))
    pd.DataFrame(rows).to_csv(ROOT/'results/pfe_summary.csv',index=False)
    comparisons=[];missing=[]
    for scope in ['rear','middle','front']:
        path=ROOT/f'results/{scope}/baseline_replays.csv'
        if not path.exists():missing.append(str(path));continue
        baseline=pd.read_csv(path)
        current=df[df.scope==scope]
        for keys,g in baseline.groupby(['scenario','controller','method'],sort=False):
            scenario,controller,method=keys
            p=current[(current.scenario==scenario)&(current.controller==controller)]
            paired=p.merge(g,on=['scope','scenario','controller','replay'],suffixes=('_pfe','_baseline'),validate='one_to_one')
            if len(paired)!=len(p) or len(paired)!=len(g):raise AssertionError('Mismatched replay set')
            np.testing.assert_allclose(paired.truth_m_pfe,paired.truth_m_baseline,atol=1e-14)
            valid=paired.identified & paired.estimate_m_pfe.notna();v=paired[valid]
            delta=10000*((v.estimate_m_pfe-v.truth_m_pfe)**2-(v.estimate_m_baseline-v.truth_m_baseline)**2)
            complete=bool(valid.all());mean=float(delta.mean());se=float(delta.std(ddof=1)/np.sqrt(len(delta)))
            comparisons.append(dict(scope=scope,scenario=scenario,controller=controller,comparator=method,
                n_attempted=len(paired),n_identified=int(valid.sum()),mse_difference_cm2=mean if complete else np.nan,
                paired_mc95_low=mean-1.96*se if complete else np.nan,paired_mc95_high=mean+1.96*se if complete else np.nan,
                conditional_identified_mse_difference_cm2=mean))
    pd.DataFrame(comparisons).to_csv(ROOT/'results/pfe_comparisons.csv',index=False)
    print('SUMMARY',len(rows),'COMPARISONS',len(comparisons),'MISSING_BASELINES',missing,flush=True)
    return rows,comparisons,missing


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--summarize-only',action='store_true');args=parser.parse_args()
    plan=json.loads((ROOT/'protocol/pfe_extension.json').read_text());freeze_sources(plan)
    if args.summarize_only:summarize();return
    if (ROOT/'results/pfe_replays.csv').exists():raise RuntimeError('PFE results already exist; use --summarize-only')
    cfg=plan['validation'];bank=load_bank();records=[];timings=[]
    for scope in cfg['scopes']:
        start=time.perf_counter();truth=reference_target(bank,scope)
        for i in range(cfg['count']):
            packets=draw(bank,scope,i,seed=cfg['seed'],phase=cfg['phase'])
            for scenario in cfg['scenarios']:
                estimate=evaluate_pfe(**packets[scenario])
                for k,c in enumerate(['BPC','SMC','PIB']):
                    records.append(dict(scope=scope,scenario=scenario,controller=c,replay=i,
                        estimate_m=estimate['estimate'][k],truth_m=truth[k],
                        minimum_norm_intercept_m=estimate['minimum_norm_intercept'][k],
                        **{field:estimate[field] for field in ['rank','columns','residual_df','identified','status','null_intercept_norm','condition','retained_condition','smallest_relative_singular']}))
            if (i+1)%256==0:print('PFE',scope,i+1,cfg['count'],'seconds',round(time.perf_counter()-start,1),flush=True)
        timings.append(dict(scope=scope,elapsed_s=time.perf_counter()-start))
    pd.DataFrame(records).to_csv(ROOT/'results/pfe_replays.csv',index=False)
    (ROOT/'results/pfe_runtime.json').write_text(json.dumps(timings,indent=2)+'\n')
    summarize()


if __name__=='__main__':main()
