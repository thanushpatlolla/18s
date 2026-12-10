"""Score one-update forecasts and link absolute, normalized and per-seed results."""
import csv
import itertools
from collections import defaultdict
import numpy as np
from study import HERE, ARCHIVE, SEEDS, next_step, Objective, algebraic_step, top, pack
from unchanged import FRESH

METHODS={'zero':'Predict zero miss','swing':'Previous half-step length','velocity':'Initial velocity','fixed':'Curvature, fixed memory','live':'Curvature + changing memory','blind':'Linearized raw gradient + changing memory'}
def write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def history():
    """Recover the preceding half-step for standing and switched-setting controls."""
    info={}
    for seed in SEEDS:
        beta=.9 if seed in SEEDS[:3] else .99
        ages=(64,192) if beta==.9 else (192,1590)
        f=ARCHIVE/f'row-tanh16-b{beta}-s{seed}-mnist-lr0.036-p1.npz'
        with np.load(f) as z:
            for age in ages:
                ws=[pack([z[f'w{t}_{i}'].astype(float) for i in range(2)]) for t in (age-1,age)]
                states=[z[f'v{age}_{i}'] for i in range(2)]
                q=(ws[1]-ws[0])/2
                info[seed,age]=q
                file=next((HERE/'runs').glob(f'{seed}-{age}-native-*.npz'))
                with np.load(file) as d: rate=.45*float(d['eta']/d['ratio'])
                w=ws[1]
                for _ in range(12):
                    delta,states=next_step(w,states,.9,rate)
                    w=w+delta
                info[seed,age+12]=delta/2
    return info

def scores():
    hist=history()
    cases=[]; rows=[]
    for f in sorted((HERE/'runs').glob('*.npz')):
        with np.load(f) as z:
            seed,age=int(z['seed']),int(z['age'])
            case=dict(seed=seed,age=age,kind=str(z['kind']),beta=float(z['beta']),rate=float(z['eta']),initial_edge=float(z['ratio']),admitted='observed' in z,
                      active_substeps=int(z['active']) if 'active' in z else '',max_ratio=float(z['max_ratio']) if 'max_ratio' in z else '',
                      replay_relative=float(z['replay_rel']) if 'replay_rel' in z else '',refinement_pct=float(z['ref_diff'])*100/z['norm'] if 'ref_diff' in z else '',
                      file=f.name)
            previous_half=hist.get((seed,age))
            case['test_accuracy']=''
            if case['kind']=='from_init':
                with np.load(HERE/'training'/f"{seed}-{age}-{case['beta']:g}-{case['rate']:g}.npz") as training:
                    previous_half=(training['raw']-training['prev'])/2
                    case['test_accuracy']=float(training['accuracy'])
            cases.append(case)
            if not case['admitted']: continue
            norm=float(z['norm'])
            vec=z['observed']; act=np.linalg.norm(vec)
            for m in METHODS:
                candidate=previous_half if m=='swing' else z[m]
                pred=np.linalg.norm(candidate)
                rows.append(dict(**case,method=m,initial_weight_norm=norm,measured_distance=act,predicted_distance=pred,
                        measured_pct=100*act/norm,predicted_pct=100*pred/norm,
                        abs_magnitude_error=abs(act-pred),abs_magnitude_error_pp=100*abs(act-pred)/norm,
                        relative_magnitude_error=abs(act-pred)/max(act,1e-15),
                        vector_error_pp=100*np.linalg.norm(candidate-vec)/norm if m!='swing' else '',
                        movement_pct=100*np.linalg.norm(z['actual_center']-z['center'])/norm))
    write('conditions.csv',cases); write('predictions.csv',rows)
    categories={'all':lambda v:True,'switched':lambda v:v['kind']=='switch','steady':lambda v:v['kind']=='steady',
        'interior':lambda v:v['active_substeps']==0,'edge_contact':lambda v:v['active_substeps']>0,
        'switched_interior':lambda v:v['kind']=='switch' and v['active_substeps']==0,
        'from_init':lambda v:v['kind']=='from_init'}
    stats=[]; seeds=[]
    for name,cut in categories.items():
        for method in METHODS:
            sub=[r for r in rows if r['method']==method and cut(r)]
            if not sub:continue
            k='abs_magnitude_error_pp'
            stats.append(dict(group=name,method=method,n=len(sub),seeds=len(set(r['seed'] for r in sub)),
                 measured_mean_pct=np.mean([r['measured_pct'] for r in sub]),mean_error_pp=np.mean([r[k] for r in sub]),
                 median_error_pp=np.median([r[k] for r in sub]),max_error_pp=max(r[k] for r in sub),
                 median_relative_percent=100*np.median([r['relative_magnitude_error'] for r in sub]),
                 mean_vector_error_pp=np.mean([r['vector_error_pp'] for r in sub]) if method!='swing' else ''))
            for s in SEEDS+FRESH:
                v=[r[k] for r in sub if r['seed']==s]
                if v: seeds.append(dict(group=name,method=method,seed=s,n=len(v),mean_error_pp=np.mean(v)))
    write('summary.csv',stats);write('seed-scores.csv',seeds)
    return cases,rows,stats

if __name__=='__main__':
    c,r,s=scores()
    for row in s:
        if row['group'] in ('all','steady','edge_contact') and row['method'] in ('velocity','fixed','live','blind'):
            print(row)
