"""Audit replay: construct actual-observation packets before estimator calls."""
import argparse,json,time,numpy as np
from analysis_common import ROOT,LEVELS,LAYERS,VEHICLES,CONTROLLERS,read,write,sha,now,primary,summary_draws,check_analysis_seal
from observed_estimate import METHODS,validate,weight_matrix,evaluate as observed_evaluate
from weights import apply_weights

SCENARIOS={'primary':('mid','imu1'),'low':('low','imu1'),'high':('high','imu1'),
           'noise':('mid','noise'),'imu2':('mid','imu2'),'short80':('mid','short80'),
           'clock_forward':('mid','clock_forward'),'clock_reverse':('mid','clock_reverse')}

def visible_outcomes(q,off,controller):
    arms=np.where(np.arange(2)[None,:]==off[:,None],0,controller)
    return np.take_along_axis(q,arms[...,None],axis=-1)[...,0].copy()

def packet(E,y,off,cs,blocks,controller,layer,directory,draw,scope='pooled',held_vehicle=None,held_block=None):
    return dict(schema='PISC_MVC_P3_OBSERVED_V1',E=E.tolist(),observed_y=y.tolist(),off_endpoint=off.tolist(),
        contexts=cs.tolist(),input_blocks=blocks.tolist(),provenance=dict(controller=controller,feature_layer=layer,scope=scope,
        held_vehicle=held_vehicle,held_block=held_block,selection_directory=directory,assignment_draw=draw))

def features(F,li,cs,blocks,layer,off):
    if not layer.startswith('clock_'):return F[LAYERS.index(layer),li,cs,blocks]
    minus=F[LAYERS.index('clock_minus'),li,cs,blocks];plus=F[LAYERS.index('clock_plus'),li,cs,blocks]
    if layer=='clock_reverse':minus,plus=plus,minus
    return np.where((np.arange(2)[None,:]==off[:,None])[...,None],minus,plus)

def pooled_directory(Q,F,li,layer,selections,assignments,directory,parity=False):
    cs=np.repeat(np.arange(18),3);blocks=selections.reshape(-1);q=Q[li,cs,blocks]
    truth=(Q[li,...,0,None]-Q[li,...,1:]).mean(axis=(0,1,2))
    errors=np.empty((8,len(METHODS),3));fixed=None
    for draw,assignment in enumerate(assignments):
        off=assignment.reshape(-1);E=features(F,li,cs,blocks,layer,off)
        # Unassigned potential outcomes are discarded separately for each controller.
        ys=[visible_outcomes(q,off,j) for j in range(1,4)]
        p=packet(E,ys[0],off,cs,blocks,'BPC',layer,directory,draw);_,_,_,_,_,target=validate(p)
        if fixed is None or layer.startswith('clock_'):
            fixed={m:weight_matrix(E,off,cs,m) for m in METHODS if not m.startswith('armwise_')}
        weights=dict(fixed)
        for m in ('armwise_pca','armwise_raw'):weights[m]=weight_matrix(E,off,cs,m)
        for mi,m in enumerate(METHODS):
            for j,y in enumerate(ys):
                estimate=apply_weights(weights[m],y,off,cs,targets=target);errors[draw,mi,j]=estimate-truth[j]
                if parity and draw==0:
                    pp=packet(E,y,off,cs,blocks,CONTROLLERS[j+1],layer,directory,draw)
                    assert abs(observed_evaluate(pp,m)['estimate_m']-estimate)<1e-10
                    write(f'data/visible/example_{layer}_{CONTROLLERS[j+1]}.json',pp)
    return errors

def pooled(scenario):
    seal=check_analysis_seal();Q,F=primary();level,layer=SCENARIOS[scenario];li=LEVELS.index(level)
    cat=np.load(ROOT/'protocol/replay_catalog.npz');cache=ROOT/f'data/audit/replay/{scenario}';cache.mkdir(parents=True,exist_ok=True)
    all_errors=[];start=time.time()
    for d in range(256):
        path=cache/f'directory_{d:03d}.npz'
        if path.exists():
            z=np.load(path);assert str(z['analysis_seal'])==seal;errors=z['errors']
        else:
            errors=pooled_directory(Q,F,li,layer,cat['selections'][d],cat['allocations'][d],d,parity=d==0)
            np.savez_compressed(path,errors=errors,analysis_seal=seal)
        all_errors.append(errors)
        if (d+1)%16==0:
            write(f'results/{scenario}_replay_status.json',dict(status='RUNNING',directories=d+1,total=256,elapsed_s=time.time()-start))
            print(scenario,d+1,'/256',flush=True)
    e=np.array(all_errors);rows=[];comparisons=[]
    for mi,m in enumerate(METHODS):
        for j,ctrl in enumerate(CONTROLLERS[1:]):
            rows.append(dict(method=m,controller=ctrl,**summary_draws(e[:,:,mi,j])))
            if mi:
                diff=(e[:,:,mi,j]**2-e[:,:,0,j]**2).mean(axis=1);mean=float(diff.mean());se=float(diff.std(ddof=1)/16)
                comparisons.append(dict(method=m,controller=ctrl,mse_difference_m2=mean,mc95_m2=[mean-1.96*se,mean+1.96*se],
                    mse_ratio=float(np.mean(e[:,:,mi,j]**2)/np.mean(e[:,:,0,j]**2))))
    write(f'results/correction_{scenario}.json',dict(status='COMPLETE',scenario=scenario,level=level,layer=layer,
        primary_method='armwise_raw',actual_observations_per_controller=108,replays=2048,
        rows=rows,comparisons_to_raw=comparisons,analysis_seal_sha256=seal))
    write(f'results/{scenario}_replay_status.json',dict(status='COMPLETE',directories=256,total=256,elapsed_s=time.time()-start))

def transfer():
    seal=check_analysis_seal();Q,F=primary();cat=np.load(ROOT/'protocol/transfer_catalog.npz')
    methods=('raw','armwise_raw','armwise_pca');rows=[];paired_comparisons=[]
    for hv in range(3):
        for hb in range(6):
            cache=ROOT/f'data/audit/transfer/v{hv}_b{hb}';cache.mkdir(parents=True,exist_ok=True)
            source_cs=np.array([c for c in range(18) if c//6!=hv]);target_cs=np.arange(hv*6,hv*6+6)
            cs=np.r_[np.repeat(source_cs,4),target_cs];target=cs//6==hv
            truth=(Q[1,target_cs,hb,:,0,None]-Q[1,target_cs,hb,:,1:]).mean(axis=(0,1))
            errors=[]
            for d in range(64):
                p=cache/f'directory_{d:03d}.npz'
                if p.exists():
                    z=np.load(p);assert str(z['analysis_seal'])==seal;err=z['errors']
                else:
                    blocks=np.r_[cat['source_blocks'][hv,hb,d].reshape(-1),np.full(6,hb)]
                    E=F[LAYERS.index('imu1'),1,cs,blocks];q=Q[1,cs,blocks];err=np.empty((8,3,3))
                    for draw,off in enumerate(cat['allocations'][hv,hb,d]):
                        ys=[visible_outcomes(q,off,j) for j in range(1,4)]
                        pp=packet(E,ys[0],off,cs,blocks,'BPC','imu1',d,draw,'held_vehicle_and_input',hv,hb)
                        validate(pp)
                        for mi,m in enumerate(methods):
                            W=weight_matrix(E,off,cs,m,target)
                            assert not W[:,target].any()
                            for j,y in enumerate(ys):err[draw,mi,j]=apply_weights(W,y,off,cs,targets=target)-truth[j]
                        if d==draw==0:
                            for j,y in enumerate(ys):
                                pp=packet(E,y,off,cs,blocks,CONTROLLERS[j+1],'imu1',d,draw,'held_vehicle_and_input',hv,hb)
                                assert abs(observed_evaluate(pp)['estimate_m']-(err[draw,1,j]+truth[j]))<1e-10
                                write(f'data/visible/transfer_v{hv}_b{hb}_{CONTROLLERS[j+1]}.json',pp)
                    np.savez_compressed(p,errors=err,analysis_seal=seal)
                errors.append(err)
            e=np.array(errors)
            for mi,m in enumerate(methods):
                for j,ctrl in enumerate(CONTROLLERS[1:]):
                    rows.append(dict(held_vehicle=VEHICLES[hv],held_block=hb,method=m,controller=ctrl,**summary_draws(e[:,:,mi,j])))
                    if mi:
                        diff=(e[:,:,mi,j]**2-e[:,:,0,j]**2).mean(axis=1);se=float(diff.std(ddof=1)/np.sqrt(64));mean=float(diff.mean())
                        paired_comparisons.append(dict(held_vehicle=VEHICLES[hv],held_block=hb,method=m,controller=ctrl,
                            mse_difference_m2=mean,mc95_m2=[mean-1.96*se,mean+1.96*se]))
            write('results/transfer_replay_status.json',dict(status='RUNNING',completed_folds=hv*6+hb+1,total_folds=18))
            print('TRANSFER',VEHICLES[hv],hb,flush=True)
    write('results/transfer.json',dict(status='COMPLETE',rows=rows,comparisons_to_raw=paired_comparisons,
        source_actual_records=96,target_actual_records=12,total_actual_records=108,replays_per_fold=512,folds=18,
        target_results_used_in_response_training=False,same_input_block_used_in_source_training=False,
        estimand='Mean benefit on the six held-out speed/location rays of one vehicle; aggregate MSE across folds is descriptive, not independent-fold uncertainty.',analysis_seal_sha256=seal))
    write('results/transfer_replay_status.json',dict(status='COMPLETE',completed_folds=18,total_folds=18))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scenario',required=True,choices=[*SCENARIOS,'transfer']);a=ap.parse_args()
    transfer() if a.scenario=='transfer' else pooled(a.scenario)
