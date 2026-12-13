"""Portable replay and result regeneration for control-benefit evaluation."""
from pathlib import Path
import argparse, hashlib, json, os, sys, time, shutil, gzip, tempfile
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
REV=ROOT/'validation'
ORIG=ROOT/'analysis/measurement/reproduction'
SCOPES=['rear','middle','front']
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'

def write(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)+'\n',encoding='utf-8')
def verify():
    files=json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))['files']
    for rel,digest in files.items():
        p=(ROOT/rel).resolve()
        assert p.is_relative_to(ROOT) and hashlib.sha256(p.read_bytes()).hexdigest()==digest,rel
    return {'verified_files':len(files)}
def modules():
    for p in [REV/'src',REV/'generalization/src',REV/'exclusion/src']:
        sys.path.insert(0,str(p))
def validation_worker(scope,count,out):
    modules();import run_observed_validation as run
    run.ROOT=Path(out)
    return run.one_scope(scope,count,2026120401)
def observed_validation(out,count,workers):
    modules();import run_observed_validation as run
    (out/'results').mkdir()
    (out/'protocol').mkdir()
    for name in ['observed_validation.json','raw_interval_extension.json','pfe_extension.json']:
        shutil.copy2(REV/'protocol'/name,out/'protocol'/name)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        reports=list(pool.map(validation_worker,SCOPES,[count]*3,[out]*3))
    run.ROOT=out;run.summarize()
    import derive_raw_intervals as raw
    raw.ROOT=out
    plan=json.loads((REV/'protocol/raw_interval_extension.json').read_text());plan['count']=count
    rows=raw.generate_raw(plan);raw.derive_comparisons(plan,rows)
    # The published paired fixed-effect estimator uses the same replay packets.
    import numpy as np,pandas as pd
    from replay_data import load_bank,reference_target,draw
    from published_pfe import evaluate_pfe
    import run_pfe_validation as pfe
    cfg=json.loads((REV/'protocol/pfe_extension.json').read_text())['validation'];bank=load_bank();records=[]
    for scope in SCOPES:
        truth=reference_target(bank,scope)
        for b in range(count):
            packets=draw(bank,scope,b,seed=cfg['seed'],phase=cfg['phase'])
            for scenario in cfg['scenarios']:
                e=evaluate_pfe(**packets[scenario])
                for k,c in enumerate(['BPC','SMC','PIB']):
                    records.append(dict(scope=scope,scenario=scenario,controller=c,replay=b,estimate_m=e['estimate'][k],truth_m=truth[k],minimum_norm_intercept_m=e['minimum_norm_intercept'][k],**{field:e[field] for field in ['rank','columns','residual_df','identified','status','null_intercept_norm','condition','retained_condition','smallest_relative_singular']}))
    pd.DataFrame(records).to_csv(out/'results/pfe_replays.csv',index=False);pfe.ROOT=out;pfe.summarize()
    return {'replays_per_region':count,'reports':reports}
def original_worker(scope,out):
    import numpy as np
    sys.path.insert(0,str(ORIG/'src'))
    import regional_evaluation as ev
    plan=json.loads((ORIG/'protocol/analysis_plan.json').read_text());n=plan['calibration_replays']+plan['validation_replays']
    Q=np.load(ORIG/'data/reference_features.npz')['Q'];S=np.load(ORIG/'data/early_samples_100hz.npz')['samples'];xy=np.load(ORIG/'data/trajectories_100hz.npz')['xy']
    records=[ev.one(b,Q,S,xy,plan,plan['scopes'][scope]) for b in range(n)]
    est,scale,comp=[np.array([r[k] for r in records]) for k in range(3)];truth=records[0][3];nc=plan['calibration_replays']
    cal={s:{m:ev.fit_calibration(est[:nc,si,mi]-truth,scale[:nc,si,mi]) for mi,m in enumerate(ev.METHODS)} for si,s in enumerate(plan['scenarios'])}
    ev.ROOT=Path(out);ev.summarize(scope,est,scale,comp,truth,plan,cal)
    np.savez_compressed(Path(out)/f'{scope}_replays.npz',estimates=est,scales=scale,components=comp,truth=truth)
    return {'scope':scope,'calibration':nc,'validation':plan['validation_replays']}
def angular_worker(scope,out,count):
    modules();import numpy as np,pandas as pd
    from run_native_validation import selected_indices,executed_metric,point_fit,read_plan
    from shared_load_data import load_bank,reference_target
    from replay_data import draw,PLAN
    bank,metrics,_=load_bank(REV/'input_library/data/compatible');plan=read_plan();groups=np.array(PLAN['scopes'][scope]);rows=[]
    targets={m:reference_target(metrics[m],groups,np.full(6,1/6)) for m in ['postcontrol_yaw','postcontrol_sideslip']}
    for b in range(count):
        packet=draw(bank,scope,b,seed=plan['replay_seed'],phase=plan['replay_phase'])['design']
        cs,blocks=selected_indices(scope,b,plan['replay_seed'],plan['replay_phase'])
        packet['y']=np.concatenate([executed_metric(metrics[m],cs,blocks,packet['off']) for m in targets],axis=-1)
        for method in ['raw','primary']:
            contrasts,status,_=point_fit(packet,method);estimate=contrasts.mean(axis=0)
            for mi,m in enumerate(targets):
                for k,c in enumerate(['BPC','SMC','PIB']):rows.append(dict(scope=scope,metric=m,controller=c,method=method,replay=b,estimate=estimate[mi*3+k],truth=targets[m][k],status=status[mi*3+k]))
    df=pd.DataFrame(rows);df.to_csv(Path(out)/f'{scope}_replays.csv',index=False)
    return {'scope':scope,'replays':count}
def angular_summary(out,frames):
    import numpy as np,pandas as pd
    df=pd.concat(frames,ignore_index=True);rows=[]
    for keys,g in df.groupby(['scope','metric','controller','method']):
        assert np.isfinite(g.estimate).all() and np.isfinite(g.truth).all()
        rows.append(dict(zip(['scope','metric','controller','method'],keys))|dict(n=len(g),benefit=float(g.truth.iloc[0]),rmse=float(np.sqrt(np.mean((g.estimate-g.truth)**2)))))
    pd.DataFrame(rows).to_csv(Path(out)/'angular_summary.csv',index=False)
def generalization_plan():
    modules()
    from run_native_validation import read_plan
    plan=read_plan()
    if plan['replays_per_region']!=1024 or plan['scopes']!=SCOPES:
        raise ValueError('Unexpected registered generalization replay design')
    for scope,digest in plan['original_calibrations'].items():
        path=ORIG/f'results/{scope}/frozen_calibration.json'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Original frozen calibration changed: '+scope)
    return plan
def generalization_worker(scope,count,out):
    modules()
    from run_native_validation import run_scope
    return run_scope(scope,count,REV/'input_library/data/compatible',out,False)
def generalization(out,workers,count=1024):
    plan=generalization_plan()
    write(out/'scoring_plan.json',plan)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        reports=list(pool.map(generalization_worker,SCOPES,[count]*3,[out]*3))
    from summarize_native import summarize
    summarize(out)
    return {'replays_per_region':count,'reports':reports,
            'scenarios':plan['scenarios'],'mixtures':list(plan['context_mixtures']),
            'scope':'New collision inputs under the same nominal law and CarSim model; high-speed weights change the target mixture only; original calibration remains frozen.'}
def generalization_summary(out):
    plan=generalization_plan()
    source=ROOT/'data/generalization'
    for scope in SCOPES:
        (out/scope).mkdir()
        for name in ['interval_replays.csv','point_replays.csv']:
            (out/scope/name).write_bytes(gzip.decompress((source/scope/(name+'.gz')).read_bytes()))
    write(out/'scoring_plan.json',plan)
    from summarize_native import summarize
    summarize(out)
    return {'mode':'Reaggregate all archived interval and point attempts; no fitting or selection',
            'replays_per_region':plan['replays_per_region'],'scenarios':plan['scenarios'],
            'mixtures':list(plan['context_mixtures'])}
def historic(out,transfer,scenario='primary'):
    import numpy as np
    src=ROOT/'vehicle_analysis'
    sys.path[:0]=[str(src/'src'),str(src/'src/estimation')]
    import evaluate as ev,project,analysis_common
    z=np.load(src/'data/analysis_bank.npz');Q,F=z['Q'],z['E']
    ev.primary=lambda:(Q,F)
    ev.check_analysis_seal=lambda:hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest()
    # The public manifest replaces only historical location-dependent checks.
    for mod in [ev,project,analysis_common]:mod.ROOT=out
    (out/'protocol').mkdir()
    for name in ['replay_catalog.npz','transfer_catalog.npz']:shutil.copy2(src/'protocol'/name,out/'protocol'/name)
    ev.transfer() if transfer else ev.pooled(scenario)
    return {'dataset':'historical 108 outcomes','mode':'held_vehicle_and_input' if transfer else 'pooled'}
def exclusion_worker(scope,out,count):
    modules();from evaluate_ablation import run_scope
    return run_scope(scope,'original',count,out)
def characterization(out):
    import numpy as np
    src=ROOT/'vehicle_analysis'
    sys.path.insert(0,str(src/'src'))
    import analyze_impact as run,project
    z=np.load(src/'data/analysis_bank.npz')
    run.primary=lambda:(z['Q'],z['E'])
    run.load_bank=lambda bank:json.loads(gzip.decompress((src/f'data/audit/{bank}_outcomes.json.gz').read_bytes()))
    run.read=lambda rel:json.loads((src/rel).read_text(encoding='utf-8'))
    run.available=lambda bank:(src/f'data/audit/{bank}_outcomes.json.gz').exists()
    run.check_analysis_seal=lambda:hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest()
    run.ROOT=out;project.ROOT=out
    (out/'protocol').mkdir()
    shutil.copy2(src/'protocol/replay_catalog.npz',out/'protocol/replay_catalog.npz')
    run.main()
    return {'analysis':'Input factors, tire variants, integration-step sensitivity from extracted outcomes; no solver execution'}
def summaries(out):
    import numpy as np,pandas as pd
    modules();import run_observed_validation as stage
    (out/'results').mkdir()
    for scope in SCOPES:
        for name in ['interval_replays.csv','baseline_replays.csv','regional_diagnostics.csv']:
            target=out/'results'/scope/name;target.parent.mkdir(exist_ok=True)
            target.write_bytes(gzip.decompress((REV/'results'/scope/(name+'.gz')).read_bytes()))
    stage.ROOT=out;stage.summarize()
    angular_summary(out,[pd.read_csv(ROOT/f'data/angular/{s}_replays.csv.gz') for s in SCOPES])
    sys.path.insert(0,str(ORIG/'src'));import regional_evaluation as ev
    plan=json.loads((ORIG/'protocol/analysis_plan.json').read_text());ev.ROOT=out/'original'
    for scope in SCOPES:
        z=np.load(ORIG/f'data/validation_{scope}.npz');cal=json.loads((ORIG/f'results/{scope}/frozen_calibration.json').read_text())['calibrations']
        ev.summarize(scope,z['estimates'],z['scales'],z['components'],z['truth'],plan,cal)
    hist=np.load(ROOT/'vehicle_analysis/data/cached_errors.npz')
    rows=[]
    for mi,m in enumerate(['raw','uge_p','pca1','raw_geometry','uge_p_l1cap2','armwise_pca','armwise_raw']):
        for k,c in enumerate(['BPC','SMC','PIB']):rows.append(dict(method=m,controller=c,rmse_cm=100*np.sqrt(np.mean(hist['pooled'][:,:,mi,k]**2))))
    pd.DataFrame(rows).to_csv(out/'pooled_summary.csv',index=False)
    rows=[]
    for v in range(3):
        for mi,m in enumerate(['raw','armwise_raw','armwise_pca']):
            for k,c in enumerate(['BPC','SMC','PIB']):rows.append(dict(vehicle=['Sedan','SUV','MPV'][v],method=m,controller=c,rmse_cm=100*np.sqrt(np.mean(hist['transfer'][v,:,:,:,mi,k]**2))))
    pd.DataFrame(rows).to_csv(out/'transfer_summary.csv',index=False)
    rows=[]
    for scenario in ['primary','low','high','noise','imu2','short80','clock_forward','clock_reverse']:
        e=hist['pooled' if scenario=='primary' else scenario]
        for mi,m in enumerate(['raw','uge_p','pca1','raw_geometry','uge_p_l1cap2','armwise_pca','armwise_raw']):
            for k,c in enumerate(['BPC','SMC','PIB']):rows.append(dict(scenario=scenario,method=m,controller=c,rmse_cm=100*np.sqrt(np.mean(e[:,:,mi,k]**2)),bias_cm=100*np.mean(e[:,:,mi,k])))
    pd.DataFrame(rows).to_csv(out/'sensing_summary.csv',index=False)
    return {'mode':'reaggregate archived per-replay arrays; no refitting',
            'analyses':['regional_calibration','observed_intervals','baseline_comparisons',
                        'measurement_sensitivity','pooled_adjustment','vehicle_transfer','angular_outcomes']}
def figures(out):
    source=ROOT/'analysis/measurement'
    target=out/'measurement';shutil.copytree(source,target)
    (target/'figures').mkdir(exist_ok=True);(target/'tables').mkdir(exist_ok=True)
    import subprocess
    subprocess.run([sys.executable,'-B',str(target/'src/build_assets.py')],check=True)
    return {'figures_directory':str(target/'figures')}
def mass_inertia(out):
    sys.path.insert(0,str(ROOT/'mass_inertia/src'))
    from analyze_mechanism import analyze
    return analyze(out/'mechanism.json')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['verify','summary','smoke','observed-validation','original','angular','generalization','generalization-summary','generalization-smoke','pooled','transfer','exclusion','figures','characterization','mass-inertia'])
    ap.add_argument('--output',type=Path);ap.add_argument('--workers',type=int,choices=[1,2,3],default=3)
    ap.add_argument('--scenario',choices=['primary','low','high','noise','imu2','short80','clock_forward','clock_reverse'],default='primary',help='Historical pooled analysis only')
    a=ap.parse_args();v=verify()
    if a.action=='verify':print(json.dumps(v));return
    if not a.output:ap.error('--output is required')
    out=a.output.resolve()
    if out.exists():raise FileExistsError('Choose a new output directory: '+str(out))
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'outputs'):raise ValueError('Within the repository use outputs/ only')
    out.mkdir(parents=True);start=time.perf_counter()
    write(out/'run.json',dict(status='STARTED',action=a.action))
    if a.action in ['smoke','observed-validation']:result=observed_validation(out,3 if a.action=='smoke' else 1024,a.workers)
    elif a.action=='summary':result=summaries(out)
    elif a.action=='figures':result=figures(out)
    elif a.action=='characterization':result=characterization(out)
    elif a.action=='mass-inertia':result=mass_inertia(out)
    elif a.action in ['generalization','generalization-smoke']:result=generalization(out,a.workers,3 if a.action=='generalization-smoke' else 1024)
    elif a.action=='generalization-summary':result=generalization_summary(out)
    elif a.action in ['pooled','transfer']:result=historic(out,a.action=='transfer',a.scenario)
    elif a.action=='original':
        with ProcessPoolExecutor(max_workers=a.workers) as pool:result=list(pool.map(original_worker,SCOPES,[out]*3))
    elif a.action=='angular':
        with ProcessPoolExecutor(max_workers=a.workers) as pool:result=list(pool.map(angular_worker,SCOPES,[out]*3,[1024]*3))
        import pandas as pd
        angular_summary(out,[pd.read_csv(out/f'{s}_replays.csv') for s in SCOPES])
    elif a.action=='exclusion':
        with ProcessPoolExecutor(max_workers=a.workers) as pool:result=list(pool.map(exclusion_worker,SCOPES,[out]*3,[1024]*3))
        modules();from evaluate_ablation import summarize
        summarize(out)
    report=dict(status='COMPLETE',action=a.action,mode='SOFTWARE_SMOKE_NOT_SCIENTIFIC' if a.action in ['smoke','generalization-smoke'] else 'REPRODUCTION',elapsed_s=time.perf_counter()-start,details=result)
    write(out/'run.json',report);print(json.dumps(report,default=str),flush=True)
if __name__=='__main__':main()
