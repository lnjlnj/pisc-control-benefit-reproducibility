"""Build analysis plots and tables from frozen regional results, without refitting."""
from pathlib import Path
import json, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'reproduction/data'; RESULTS=ROOT/'reproduction/results'
SRC=ROOT.parents[1]/'vehicle_analysis/results'
for name in ['impact','axes']:
    dest=DATA/f'characterization_{name}.json'
    if not dest.exists(): shutil.copy2(SRC/f'{name}.json',dest)
impact=json.loads((DATA/'characterization_impact.json').read_text())
axes=json.loads((DATA/'characterization_axes.json').read_text())
reports={s:json.loads((RESULTS/s/'interval_validation.json').read_text()) for s in ['rear','middle','front']}
C=['BPC','SMC','PIB']; colors=['#0072B2','#D55E00','#009E73']; marks=['o','s','^']
V=['D_sedan','D_suv','D_mpv']; VN=['Sedan','SUV','MPV']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'axes.labelsize':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    fig.savefig(ROOT/f'figures/{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(ROOT/f'figures/{name}.svg',bbox_inches='tight')
    plt.close(fig)
def get(scope,s,c,m='armwise_raw',rule='matched_calibration'):
    return next(r for r in reports[scope]['rows'] if (r['scenario'],r['controller'],r['method'],r['interval'])==(s,c,m,rule))
def tex(path,s): (ROOT/path).write_text(s.strip()+'\n',encoding='utf-8')
def table(name,caption,label,columns,head,rows,note='',wide=True):
    env='table*' if wide else 'table'
    tex(f'tables/{name}.tex',f'\\begin{{{env}}}[t]\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\centering\\small\n\\begin{{tabular}}{{{columns}}}\n\\hline\n'+head+r'\\'+'\n\\hline\n'+'\n'.join(rows)+'\n\\hline\n\\end{tabular}\n'+('\\par\\smallskip\\begin{minipage}{\\linewidth}\\footnotesize '+note+'\\end{minipage}\n' if note else '')+f'\\end{{{env}}}')

# Target first; RMS bands describe uncertainty of RMS, not target dispersion.
fig,axs=plt.subplots(2,3,figsize=(7.25,4.25),sharex=True,sharey=True,layout='constrained')
for vi,v in enumerate(V):
    for ci,c in enumerate(C):
        a=[next(r for r in impact['table'] if (r['vehicle'],r['controller'],r['level'])==(v,c,l)) for l in ['low','mid','high']]
        axs[0,vi].plot([.5,1,2],[r['mean_target_gain_cm'] for r in a],color=colors[ci],marker=marks[ci],label=c,lw=1.7)
        axs[1,vi].fill_between([.5,1,2],[r['rms_pointwise_boot95_cm'][0] for r in a],[r['rms_pointwise_boot95_cm'][1] for r in a],facecolor=to_rgba(colors[ci],.12),edgecolor=to_rgba(colors[ci],.6),hatch=['///','\\\\','...'][ci],linewidth=.5)
        axs[1,vi].plot([.5,1,2],[r['rms_cm'] for r in a],color=colors[ci],marker=marks[ci],lw=1.7)
    axs[0,vi].set_title(VN[vi]);axs[1,vi].set_xlabel(r'Mismatch amplitude $\rho$')
    for ax in axs[:,vi]:
        ax.set_xticks([.5,1,2],['0.5','1','2']);ax.grid(alpha=.2)
        ax.set_ylim(0,140)
axs[0,0].set_ylabel('Mean target\nbenefit (cm)');axs[1,0].set_ylabel('Single-pair\nmismatch RMS (cm)')
axs[0,0].legend(loc='lower left',ncols=3,fontsize=7,handlelength=1,columnspacing=.8)
save(fig,'mismatch_response')
tex('figures/mismatch_response.tex',r'''
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{figures/mismatch_response.png}
\caption{Mean target benefit (top) and single-pair mismatch RMS (bottom) over all three side-impact regions. Each vehicle uses 36 normalized rays at each amplitude; each top-row point averages the targets at that same amplitude. All panels share the same 0--140 cm scale. Colors and symbols identify controllers consistently; distinct hatches distinguish overlapping bands. Bands are pointwise 95\% intervals for RMS from 2000 stratified ray-bootstrap resamples, not uncertainty intervals around the mean benefit.}
\label{fig:results_mismatch}
\end{figure*}
''')
# Signed error at three side-contact positions.
fig,axs=plt.subplots(1,3,figsize=(7.25,3.9),layout='constrained',sharey=True)
for j,(sector,title) in enumerate(zip(['rear','central','front'],['Rear-side','Mid-side','Front-side'])):
    values=np.array([[100*next(r['mismatch_error_orientation0_m'] for r in axes['rows'] if (r['vehicle'],r['controller'],r['sector'],r['factor'],r['level'])==(v,c,sector,f,'mid')) for f in ['impulse','angle','location','duration']] for v in V for c in C])
    im=axs[j].imshow(values,cmap='RdBu_r',vmin=-90,vmax=90,aspect='auto')
    axs[j].set_title(title);axs[j].set_xticks(range(4),['Impulse','Angle','Position','Duration'],rotation=35,ha='right')
    axs[j].set_yticks(range(9),[f'{v} / {c}' for v in VN for c in C],fontsize=8)
    for i in range(9):
        f=int(abs(values[i]).argmax());axs[j].add_patch(Rectangle((f-.48,i-.48),.96,.96,fill=False,lw=1.4,edgecolor='black'))
        for k in range(4):axs[j].text(k,i,f'{values[i,k]:.1f}',ha='center',va='center',fontsize=7,color='white' if abs(values[i,k])>48 else 'black')
    for yy in [2.5,5.5]:axs[j].axhline(yy,color='white',lw=1)
fig.colorbar(im,ax=axs,shrink=.9,pad=.02,label='Signed mismatch d (cm)')
save(fig,'input_factors')
tex('figures/input_factors.tex',r'''
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{figures/input_factors.png}
\caption{Signed mismatch $d$ for 108 medium-amplitude single-factor responses at 54 km/h. All panels represent side impacts; rear, middle and front specify longitudinal contact location. For the displayed assignment $A=+1$, $d>0$ overstates and $d<0$ understates the pair target. The response $Q$ itself is nonnegative. Reversing assignment reverses the mismatch contribution. Black outlines identify the largest $|d|$ per row; colors use one shared scale. Half-differences are $0.1J$, $3^{\circ}$, $0.05L$ and 10 ms.}
\label{fig:results_factors}
\end{figure*}
''')
# Regional target and mismatch, independent of observation replay.
regionstats={};rows=[]
for ix,s in enumerate(['rear','middle','front']):
    regionstats[s]={};vals=[]
    for c in C:
        rr=[r for r in impact['cases'] if r['level']=='mid' and r['controller']==c and r['context']%3==ix]
        mu=100*np.mean([r['target_gain_m'] for r in rr]);rms=100*np.sqrt(np.mean([r['mismatch_error_orientation0_m']**2 for r in rr]))
        assert len(rr)==36
        regionstats[s][c]={'mean_target_cm':mu,'mismatch_rms_cm':rms}
        vals.extend([f'{mu:.2f}',f'{rms:.2f}'])
    rows.append(' & '.join([['Rear-side','Mid-side','Front-side'][ix]]+vals)+r'\\')
table('regional_characterization','Regional Mean Benefit and Single-Pair Mismatch at Medium Amplitude (cm)','tab:regional_characterization','lrrrrrr',r'Region & BPC mean & BPC RMS & SMC mean & SMC RMS & PIB mean & PIB RMS',rows,'Each regional summary uses 36 pairs across three vehicles, two speeds and six rays. The mean benefit and mismatch RMS summarize different quantities.')
# Main numerical table: joint noise, primary rear domain.
rows=[]
for c in C:
    a=get('rear','joint',c);b=get('rear','joint',c,'raw');lo,hi=a['coverage_mc95']
    rows.append(f"{c} & {b['rmse_cm']:.2f} & {a['rmse_cm']:.2f} & {b['mean_width_cm']:.2f} & {a['mean_width_cm']:.2f} & {100*b['coverage']:.1f} & {100*a['coverage']:.1f} & [{100*lo:.1f}, {100*hi:.1f}]"+r'\\')
table('rear_results','Rear-Side Benefit Evaluation with Joint Observation Errors: 36 Executed Outcomes per Controller','tab:rear_results','lrrrrrrl',r'Controller & \multicolumn{2}{c}{RMSE (cm)} & \multicolumn{2}{c}{Mean width (cm)} & \multicolumn{2}{c}{Coverage (\%)} & Adjusted coverage\\ & Raw & Adjusted & Raw & Adjusted & Raw & Adjusted & MC 95\% interval',rows,'RMSE describes the point estimate before interval centering. Width and coverage describe matched simulation-calibrated intervals, frozen after 512 calibration replays and evaluated on 1024 independently seeded replays.')
# Matched interval performance across the six original scenarios.
S=['design','imu','response','joint','timing','clock'];labels=['Design','IMU','Response','Joint','Random\ntime','Arm\nclock']
fig,axs=plt.subplots(2,3,figsize=(7.25,4.2),sharex=True,sharey='row',layout='constrained')
for j,c in enumerate(C):
    for mi,(m,color,marker) in enumerate([('raw','#666666','s'),('armwise_raw',colors[j],'o')]):
        rr=[get('rear',s,c,m) for s in S];x=np.arange(6)+(mi-.5)*.12
        val=np.array([r['coverage']*100 for r in rr]);err=np.array([np.array(r['coverage_mc95'])*100 for r in rr]).T
        axs[0,j].errorbar(x,val,yerr=np.array([val-err[0],err[1]-val]),fmt=marker+'-',color=color,ms=3,lw=1,capsize=2,label='Raw' if mi==0 else 'Adjusted')
        axs[1,j].plot(x,[r['mean_width_cm'] for r in rr],marker+'-',color=color,ms=3,lw=1)
    axs[0,j].axhline(95,color='black',ls='--',lw=.7);axs[0,j].set_title(c);axs[0,j].set_ylim(91,100)
    axs[1,j].set_xticks(range(6),labels,rotation=45,ha='right',fontsize=7);axs[1,j].set_ylim(0,100)
    for ax in axs[:,j]:ax.grid(alpha=.18)
axs[0,0].legend(fontsize=7,loc='lower left');axs[0,0].set_ylabel('Coverage (%)');axs[1,0].set_ylabel('Mean interval width (cm)')
save(fig,'results_uncertainty')
tex('figures/uncertainty_validation.tex',r'''
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{figures/results_uncertainty.png}
\caption{Rear-side benefit intervals under six observation scenarios. Every point uses calibration matched to its scenario; ``Arm clock'' uses OFF/ON offsets of $-2/+2$ ms with hard windows. Bars show Wilson 95\% Monte Carlo intervals from 1024 validation replays. The dashed line marks nominal 95\% coverage. The 512 calibration replays are separate. Performance is conditional on the fixed regional library and declared measurement laws. The unchanged-calibration protocol comparison appears in Fig.~\ref{fig:timing_protocol}.}
\label{fig:uncertainty_validation}
\end{figure*}
''')
# Acquisition intervention, same residual timing error and frozen aligned calibration.
fig,axs=plt.subplots(1,3,figsize=(7.25,2.7),layout='constrained')
for ci,c in enumerate(C):
    rr=[get('rear','joint',c),get('rear','clock',c,rule='aligned_calibration'),get('rear','clock_interp',c,rule='aligned_calibration')]
    for j,key in enumerate(['bias_after_calibration_cm','rmse_cm','coverage']):
        v=[r[key]*(100 if key=='coverage' else 1) for r in rr]
        axs[j].plot(range(3),v,marker=marks[ci],color=colors[ci],lw=1.5,label=c)
        if key=='coverage':
            limits=np.array([r['coverage_mc95'] for r in rr])*100
            axs[j].errorbar(np.arange(3)+(ci-1)*.04,v,yerr=[np.array(v)-limits[:,0],limits[:,1]-np.array(v)],fmt='none',ecolor=colors[ci],lw=.7,capsize=2)
for ax,title in zip(axs,['Residual mean error (cm)','Point-estimate RMSE (cm)','Coverage (%)']):
    ax.set_title(title,fontsize=10);ax.set_xticks(range(3),['Aligned','Shifted\nhard','Shifted\ninterp.'],fontsize=8);ax.grid(alpha=.2)
axs[0].axhline(0,color='black',ls='--',lw=.7);axs[0].set_ylim(-7.5,.6);axs[1].set_ylim(9,15);axs[2].set_ylim(93,100);axs[2].axhline(95,color='black',ls='--',lw=.7)
axs[1].legend(fontsize=7,loc='upper left')
save(fig,'timing_protocol')
tex('figures/timing_protocol.tex',r'''
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{figures/timing_protocol.png}
\caption{Rear-side acquisition comparison using the same 100-Hz streams, noise realizations, selected pairs and assignments. Shifted methods both retain OFF/ON registration errors of $-2/+2$ ms; interpolation does not estimate or remove this residual error. All intervals and residual mean errors use the frozen aligned joint calibration. RMSE describes the uncentered point estimate. Coverage bars are Wilson 95\% Monte Carlo intervals. Interpolation reduces the systematic shift, while both shifted protocols retain point coverage above 95\% in this regional experiment.}
\label{fig:timing_protocol}
\end{figure*}
''')
# Compact regional comparison.
rows=[]
for s in ['rear','middle','front']:
    for c in C:
        a=get(s,'joint',c);b=get(s,'joint',c,'raw');delta=next(r for r in reports[s]['paired_mse'] if r['scenario']=='joint' and r['controller']==c)
        lo,hi=delta['paired_mc95_cm2']
        rows.append(f"{s.title()}-side & {c} & {b['rmse_cm']:.2f} & {a['rmse_cm']:.2f} & {100*a['coverage']:.1f} & {a['mean_width_cm']:.2f} & [{lo:.2f}, {hi:.2f}]"+r'\\')
table('regional_validation','Regional Comparison under the Same Joint Observation Model and Regional Outcome Budget','tab:regional_validation','llrrrrl',r'Region & Control & Raw RMSE & Adj. RMSE & Adj. cov. & Adj. width & Paired MSE difference\\ & & (cm) & (cm) & (\%) & (cm) & MC 95\% interval (cm$^2$)',rows,'Each region uses its own six contexts, 18 pairs and 36 executed outcomes. Intervals use calibration matched to that region. MSE difference is adjusted minus raw; negative values favor adjustment. The region-specific targets differ, so raw error magnitudes are not estimates of one common target.')
# Full matched result table, all 8 scenarios.
sl={'design':'Design','imu':'IMU','response':'Response','joint':'Joint','timing':'Random time / hard','clock':'Arm clock / hard','timing_interp':'Random time / interp.','clock_interp':'Arm clock / interp.'}
rows=[]
for s in sl:
    for c in C:
        a=get('rear',s,c);b=get('rear',s,c,'raw');lo,hi=a['coverage_mc95']
        rows.append(f"{sl[s] if c=='BPC' else ''} & {c} & {b['rmse_cm']:.2f} & {a['rmse_cm']:.2f} & {a['bias_cm']:.2f} & {100*b['coverage']:.1f} & {100*a['coverage']:.1f} & [{100*lo:.1f}, {100*hi:.1f}] & {b['mean_width_cm']:.2f} & {a['mean_width_cm']:.2f}"+r'\\')
table('uncertainty_all','Complete Rear-Side Matched-Calibration Validation','tab:uncertainty_all','llrrrrrlrr',r'Scenario & Control & \multicolumn{2}{c}{RMSE (cm)} & Adj. bias & \multicolumn{2}{c}{Coverage (\%)} & Adj. cov. MC 95\% & \multicolumn{2}{c}{Width (cm)}\\ & & Raw & Adj. & (cm) & Raw & Adj. & interval (\%) & Raw & Adj.',rows,'Each row uses 1024 independently seeded validation replays. Bias and RMSE refer to the point estimator before interval centering. Nominal coverage is 95\%. Raw results repeat across scenarios that modify only the auxiliary channel; these are the same shared replays, not additional independent evidence.')
rows=[]
budget=json.loads((RESULTS/'rear/source_decomposition.json').read_text())
for c in C:
    for m in ['raw','armwise_raw']:
        r=next(r for r in budget['rows'] if (r['scenario'],r['controller'],r['method'])==('joint',c,m))
        vals=r['component_variance_cm2']+[r['twice_cross_covariance_cm2'],r['total_variance_cm2']]
        rows.append(' & '.join([c,'Raw' if m=='raw' else 'Adjusted']+[f'{v:.3f}' for v in vals])+r'\\')
table('uncertainty_budget','Rear-Side Joint-Scenario Error Accounting (cm$^2$)','tab:uncertainty_budget','llrrrrrr',r'Controller & Method & Selection & Clean residual & Auxiliary & Response & Cross terms & Total variance',rows,'The four sequential increments sum exactly to estimation error. Cross terms are twice the sum of off-diagonal covariances; they are retained with their signs. The response increment includes its interaction with the auxiliary processing. Bias is reported separately.')
rows=[]
for c in C:
    for s in ['joint','clock','clock_interp']:
        a=get('rear',s,c,rule='matched_calibration' if s=='joint' else 'aligned_calibration')
        rows.append(f"{c} & {sl[s]} & {a['bias_after_calibration_cm']:.2f} & {a['rmse_cm']:.2f} & {100*a['coverage']:.1f} & {a['mean_width_cm']:.2f}"+r'\\')
table('timing_protocol','Rear-Side Protocol Comparison with Frozen Aligned Calibration','tab:timing_protocol','llrrrr',r'Control & Processing & Residual mean & RMSE & Coverage & Width\\ & & error (cm) & (cm) & (\%) & (cm)',rows,'The aligned row is the joint scenario. Shifted hard and interpolated processing share the same residual timing errors. The residual mean subtracts the aligned calibration bias; RMSE describes the uncentered point estimator.')
(RESULTS/'regional_characterization.json').write_text(json.dumps(regionstats,indent=2)+'\n')
summary={c:{'rmse_reduction_pct':100*(1-get('rear','joint',c)['rmse_cm']/get('rear','joint',c,'raw')['rmse_cm']),'width_reduction_pct':100*(1-get('rear','joint',c)['mean_width_cm']/get('rear','joint',c,'raw')['mean_width_cm'])} for c in C}
(RESULTS/'analysis_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
print('Built analysis plots and result tables from frozen results.')
