"""Registered input-mismatch statistics, finite differences, and sensitivity analyses."""
import itertools,numpy as np
from analysis_common import ROOT,VEHICLES,CONTROLLERS,LEVELS,read,write,primary,load_bank,check_analysis_seal

def pair_values(q,k):
    tau=float((q[:,0]-q[:,k]).mean());d=float(((q[:,0]+q[:,k])/2)@[1,-1])
    observed=tau+d*np.array([1,-1]);strict=tau*observed<0
    material=strict&(abs(tau)>.05)&(abs(observed)>.05)
    return dict(target_gain_m=tau,mismatch_error_orientation0_m=d,observed_gains_m=observed.tolist(),
                strict_flips=int(strict.sum()),material_5cm_flips=int(material.sum()))

def qpair(lookup,ends):return np.array([[lookup[cid,ctrl]['Q_m'] for ctrl in CONTROLLERS] for cid in ends])
def available(bank):
    p=ROOT/f'protocol/{bank}_status.json';q=ROOT/f'data/audit/{bank}_outcomes.json'
    return p.exists() and q.exists() and read(p.relative_to(ROOT))['status']=='COMPLETE' and len(read(q.relative_to(ROOT)))==read(p.relative_to(ROOT))['total']

def main():
    seal=check_analysis_seal();Q,_=primary();boot=np.load(ROOT/'protocol/replay_catalog.npz')['bootstrap_rays']
    table=[];cases=[];rankings=[];amplitude=[]
    for vi,v in enumerate(VEHICLES):
        q=Q[:,vi*6:(vi+1)*6]
        for k,ctrl in enumerate(CONTROLLERS[1:],1):
            tau=(q[...,0]-q[...,k]).mean(axis=-1);s=(q[...,0]+q[...,k])/2;d=s[...,0]-s[...,1]
            observed=tau[...,None]+d[...,None]*np.array([1,-1]);strict=tau[...,None]*observed<0
            material=strict&(abs(tau[...,None])>.05)&(abs(observed)>.05);rms_boot=[]
            for li,level in enumerate(LEVELS):
                sampled=d[li][np.arange(6)[None,:,None],boot];rms=np.sqrt(np.mean(sampled**2,axis=(-2,-1)));rms_boot.append(rms)
                table.append(dict(vehicle=v,controller=ctrl,level=level,independent_rays=36,orientations=72,
                    rms_cm=100*float(np.sqrt(np.mean(d[li]**2))),rms_pointwise_boot95_cm=(100*np.quantile(rms,[.025,.975])).tolist(),
                    maximum_absolute_error_cm=100*float(abs(d[li]).max()),mean_target_gain_cm=100*float(tau[li].mean()),
                    strict_flips=int(strict[li].sum()),material_5cm_flips=int(material[li].sum())))
                for stratum in range(6):
                    for b in range(6):cases.append(dict(vehicle=v,controller=ctrl,level=level,context=vi*6+stratum,block=b,
                        **pair_values(q[li,stratum,b],k)))
            for lo,hi in [(0,1),(1,2),(0,2)]:
                db=rms_boot[hi]-rms_boot[lo]
                amplitude.append(dict(vehicle=v,controller=ctrl,comparison=f'{LEVELS[hi]}-{LEVELS[lo]}',
                    rms_difference_cm=100*float(np.sqrt(np.mean(d[hi]**2))-np.sqrt(np.mean(d[lo]**2))),
                    difference_pointwise_boot95_cm=(100*np.quantile(db,[.025,.975])).tolist(),
                    rays_with_smaller_error_at_larger_mismatch=int((abs(d[hi])<abs(d[lo])).sum())))
        for a,b in itertools.combinations(range(1,4),2):
            target=(q[...,a]-q[...,b]).mean(axis=-1);obs=np.stack([q[...,0,a]-q[...,1,b],q[...,1,a]-q[...,0,b]],axis=-1)
            flip=target[...,None]*obs<0;material=flip&(abs(target[...,None])>.05)&(abs(obs)>.05)
            for li,level in enumerate(LEVELS):rankings.append(dict(vehicle=v,controllers=[CONTROLLERS[a],CONTROLLERS[b]],level=level,
                strict_flips=int(flip[li].sum()),material_5cm_flips=int(material[li].sum()),orientations=72))
    write('results/impact.json',dict(status='COMPLETE',table=table,cases=cases,amplitude_comparisons=amplitude,controller_rankings=rankings,
        analysis_seal_sha256=seal,bootstrap_replicates=len(boot),interpretation='Conditional test-space sensitivity; 36 shared independent rays, not 2592 independent accidents.'))
    auxiliary()

def auxiliary():
    rows=load_bank('randomized');ref={(r['collision_id'],r['controller']):r for r in rows};pairs=read('data/pairs.json')
    status={b:available(b) for b in ['axes','absolute','tires','numerical']}
    if status['axes']:
        rows=load_bank('axes');look={(r['collision_id'],r['controller']):r for r in rows};configs=read('data/axes_runs.json')
        groups={};zeros={}
        for c in configs:
            if c['controller']!='OFF':continue
            if c['factor']=='zero':zeros[c['vehicle_id'],c['nominal_sector']]=c['collision_id']
            else:groups.setdefault(c['pair_id'],[]).append(c)
        out=[]
        for pid,ends in groups.items():
            ends=sorted(ends,key=lambda c:c['endpoint']);a,b=ends;qp=qpair(look,[a['collision_id'],b['collision_id']])
            key={'impulse':'J_Ns','angle':'theta_deg','location':'x_contact_m','duration':'impact_duration_s'}[a['factor']]
            half=(b[key]-a[key])/2;center=zeros[a['vehicle_id'],a['nominal_sector']]
            for k,ctrl in enumerate(CONTROLLERS[1:],1):
                mid0=look[center,'OFF']['Q_m'];midk=look[center,ctrl]['Q_m']
                out.append(dict(vehicle=a['vehicle_id'],sector=a['nominal_sector'],controller=ctrl,factor=a['factor'],level=a['level'],
                    input_half_difference=half,input_units={'impulse':'N s','angle':'deg','location':'m','duration':'s'}[a['factor']],
                    **pair_values(qp,k),zero_mismatch_gain_m=mid0-midk,
                    off_symmetric_slope=(qp[1,0]-qp[0,0])/(2*half),on_symmetric_slope=(qp[1,k]-qp[0,k])/(2*half),
                    off_symmetric_curvature=(qp[:,0].sum()-2*mid0)/half**2,on_symmetric_curvature=(qp[:,k].sum()-2*midk)/half**2))
        write('results/axes.json',dict(status='COMPLETE',rows=out,speed_kmh=54,
            interpretation='Finite-difference curves at 9 predeclared centers. Factor rankings depend on the declared input ranges; whole-vehicle comparisons do not identify a mass-only effect.'))
    if status['absolute']:
        look={(r['collision_id'],r['controller']):r for r in load_bank('absolute')};out=[]
        for v in VEHICLES:
            subset=[p for p in pairs if p['vehicle_id']==v and p['block']==0 and p['level']=='mid']
            for k,ctrl in enumerate(CONTROLLERS[1:],1):
                normalized=[];absolute=[]
                for p in subset:
                    normalized.append(pair_values(qpair(ref,p['endpoints']),k)['mismatch_error_orientation0_m'])
                    absolute.append(pair_values(qpair(ref if v=='D_sedan' else look,p['endpoints']),k)['mismatch_error_orientation0_m'])
                out.append(dict(vehicle=v,controller=ctrl,rays=6,equal_J_over_m_rms_cm=100*float(np.sqrt(np.mean(np.square(normalized)))),
                    equal_J_rms_cm=100*float(np.sqrt(np.mean(np.square(absolute))))))
        write('results/absolute.json',dict(status='COMPLETE',rows=out,reference_vehicle='D_sedan',
            interpretation='Same absolute impulse; contact coordinates still scale with vehicle geometry.'))
    if status['tires']:
        rows=load_bank('tires');look={(r['collision_id'],r['controller'],r['tire_variant']):r for r in rows};out=[]
        for v in VEHICLES:
            p=next(p for p in pairs if p['vehicle_id']==v and p['ray_id']=='v54_rear_r0' and p['level']=='mid')
            for variant in ['native','c080','c120','r080','r120']:
                qp=np.array([[look[cid,ctrl,variant]['Q_m'] for ctrl in CONTROLLERS] for cid in p['endpoints']])
                for k,ctrl in enumerate(CONTROLLERS[1:],1):out.append(dict(vehicle=v,controller=ctrl,variant=variant,
                    baseline=pair_values(qpair(ref,p['endpoints']),k),variant_result=pair_values(qp,k)))
        write('results/tires.json',dict(status='COMPLETE',rows=out,scope='Sensitivity analysis: one endpoint pair per vehicle, 54 km/h rear contact. No population tyre-variability claim.'))
    if status['numerical']:
        rows=load_bank('numerical');look={(r['collision_id'],r['controller'],r['setting_us']):r for r in rows};deltas=[];pairrows=[]
        for r in rows:
            base=ref[r['collision_id'],r['controller']]
            deltas.append(dict(run_id=r['run_id'],vehicle=r['vehicle_id'],controller=r['controller'],setting_us=r['setting_us'],
                Q_m=r['Q_m'],Q_main_m=base['Q_m'],difference_cm=100*(r['Q_m']-base['Q_m'])))
        for p in pairs:
            if p['block']!=0 or p['level']!='mid':continue
            grids={62.5:qpair(ref,p['endpoints'])}
            for step in [31.25,15.625]:grids[step]=np.array([[look[cid,ctrl,step]['Q_m'] for ctrl in CONTROLLERS] for cid in p['endpoints']])
            for k,ctrl in enumerate(CONTROLLERS[1:],1):pairrows.append(dict(pair_id=p['pair_id'],vehicle=p['vehicle_id'],controller=ctrl,
                grids={str(step):pair_values(q,k) for step,q in grids.items()}))
        adjacent=[100*(look[cid,ctrl,15.625]['Q_m']-r['Q_m']) for (cid,ctrl,step),r in look.items() if step==31.25]
        write('results/numerical.json',dict(status='COMPLETE',Q_differences=deltas,pair_sensitivity=pairrows,
            max_fine_adjacent_Q_change_cm=float(np.max(abs(np.array(adjacent)))),
            interpretation='Same 144 predeclared trajectories on 3 step sizes; numerical sensitivity of this subset, not a bound for the full library.'))
    write('results/impact_analysis_status.json',dict(status='COMPLETE' if all(status.values()) else 'PRIMARY_COMPLETE_AUXILIARY_PENDING',auxiliary=status))
    print('IMPACT',status,flush=True)

if __name__=='__main__':main()
