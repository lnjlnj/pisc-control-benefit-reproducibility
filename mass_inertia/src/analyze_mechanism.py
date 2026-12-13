"""Recompute mass/inertia responses from recorded OFF/ON endpoint responses."""
from pathlib import Path
from collections import defaultdict
import argparse, json, math
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

METRICS=('signed_d_m','absolute_d_m','target_gain_m','off_mean_Q_m','on_mean_Q_m',
    'off_endpoint0_Q_m','off_endpoint1_Q_m','on_endpoint0_Q_m','on_endpoint1_Q_m')

def pair(q):
    q=np.asarray(q,dtype=float);assert q.shape==(2,2)
    tau=float(((q[0,0]-q[0,1])+(q[1,0]-q[1,1]))/2)
    d=float(((q[0,0]+q[0,1])-(q[1,0]+q[1,1]))/2)
    actual=[float(q[0,0]-q[1,1]),float(q[1,0]-q[0,1])]
    assert np.allclose(actual,[tau+d,tau-d],rtol=0,atol=1e-12)
    strict=[tau*g<0 for g in actual]
    return dict(target_gain_m=tau,signed_d_m=d,absolute_d_m=abs(d),observed_gains_m=actual,
        off_mean_Q_m=float(q[:,0].mean()),on_mean_Q_m=float(q[:,1].mean()),
        off_endpoint0_Q_m=float(q[0,0]),off_endpoint1_Q_m=float(q[1,0]),
        on_endpoint0_Q_m=float(q[0,1]),on_endpoint1_Q_m=float(q[1,1]),
        strict_flips=sum(strict),material_5cm_flips=sum(s and abs(tau)>.05 and abs(g)>.05 for s,g in zip(strict,actual)))

def differences(values):
    z=np.asarray(values,dtype=float);assert z.shape==(3,3)
    return dict(mass_first=(z[2,1]-z[0,1])/.2,inertia_first=(z[1,2]-z[1,0])/.2,
        mass_second=(z[2,1]-2*z[1,1]+z[0,1])/.01,inertia_second=(z[1,2]-2*z[1,1]+z[1,0])/.01,
        mass_inertia_mixed=(z[2,2]-z[2,0]-z[0,2]+z[0,0])/.04)

def analyze(output, source=None):
    source=Path(source) if source is not None else ROOT/'results/mechanism.json'
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    recorded=json.loads(source.read_text(encoding='utf-8'))
    cases=[]
    for original in recorded['cases']:
        q=[[original['off_endpoint0_Q_m'],original['on_endpoint0_Q_m']],
           [original['off_endpoint1_Q_m'],original['on_endpoint1_Q_m']]]
        values=pair(q)
        for name,value in values.items():
            assert np.allclose(value,original[name],rtol=0,atol=1e-12),name
        cases.append(dict(original,**values))
    grids=defaultdict(dict)
    for row in cases:
        key=row['vehicle_id'],row['controller'],row['sector'],row['normalization']
        pos=round(row['sprung_mass_multiplier']*10),round(row['sprung_Izz_multiplier']*10)
        assert pos not in grids[key]
        grids[key][pos]=row
    contrasts=[]
    for (vehicle,controller,sector,normalization),group in grids.items():
        assert len(group)==9
        for metric in METRICS:
            values=[[group[a,b][metric] for b in [9,10,11]] for a in [9,10,11]]
            contrasts.append(dict(vehicle_id=vehicle,controller=controller,sector=sector,
                normalization=normalization,response=metric,matrix=values,baseline=values[1][1],
                **{k:float(v) for k,v in differences(values).items()}))
    groups=defaultdict(list)
    for row in cases:
        groups[row['vehicle_id'],row['controller'],row['normalization'],row['sprung_mass_multiplier'],row['sprung_Izz_multiplier']].append(row)
    summaries=[]
    for (vehicle,controller,normalization,mass,inertia),group in groups.items():
        assert len(group)==3 and {row['sector'] for row in group}=={'rear','central','front'}
        summaries.append(dict(vehicle_id=vehicle,controller=controller,normalization=normalization,
            sprung_mass_multiplier=mass,sprung_Izz_multiplier=inertia,
            three_region_rms_d_cm=100*math.sqrt(sum(row['signed_d_m']**2 for row in group)/3),
            mean_target_gain_cm=100*sum(row['target_gain_m'] for row in group)/3))
    result=dict(recorded,cases=cases,finite_differences=contrasts,three_region_summaries=summaries,
                processing='Recomputed from recorded endpoint responses; no native simulation or extraction.')
    assert len(cases)==486 and len(contrasts)==486 and len(summaries)==162
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return {'cases':len(cases),'finite_difference_rows':len(contrasts),'regional_summaries':len(summaries)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    args=parser.parse_args()
    print(json.dumps(analyze(args.output,args.source),indent=2))
if __name__=='__main__':main()
