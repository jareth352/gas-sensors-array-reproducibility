"""Fixed v6 gate; full-pipeline seed x history-window sensitivity.

Every prediction, fit membership and gate decision is retained for a separate audit.
This script does not modify v6. Future outputs are not used to tune any parameter.
"""
from pathlib import Path
import sys,json,hashlib,datetime,time,argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'acs_revision_20261006_v6_mechanism_gate'/'analysis'))
from common import load_data,stacked,complete,rf,importance,correlation,select,ba,eligible_inner

def run(data,plan_path,out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'experiment_protocol.json').exists():raise RuntimeError('Finished outputs exist: use another folder.')
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    lock=out/'freeze_record.json'
    freeze={'utc_before_any_fit':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'plan_sha256':digest(plan_path),'runner_sha256':digest(Path(__file__)),
      'v6_common_sha256':digest(ROOT/'acs_revision_20261006_v6_mechanism_gate/analysis/common.py')}
    if lock.exists():assert json.loads(lock.read_text(encoding='utf-8'))['plan_sha256']==freeze['plan_sha256']
    else:lock.write_text(json.dumps(freeze,indent=2),encoding='utf-8')
    families=plan['candidate_families_order']; seeds=plan['seeds_full_pipeline'];windows=plan['windows_prior_units']
    traces=[]; fits={}; models={}; initial={}; meta=[]; arrays={}; decisions=[]; inner_rows=[]; outer=[]; gates=[]
    def fitted(name,hs,origin,seed,reference=False):
        ds=data[name]; sampling=20261005+origin
        key=(name,tuple(hs),sampling if ds['M']==16 and not reference else 0,seed,reference)
        if key in fits:return fits[key]
        x,y,ids=stacked(ds,hs);scale=StandardScaler().fit(x);z=scale.transform(x)
        m=rf(z,y,seed);phi,ix=importance(m,z,y,sampling,0 if reference else ds['M']);c,const=correlation(x)
        fid=f'F{len(traces):04}'
        traces.append({'fit_id':fid,'dataset':name,'history_units':hs,'history_rows':ids.tolist(),
          'explanation_rows':ids[ix].tolist(),'reference':reference,'RF_seed':seed,
          'sampling_seed':sampling,'scaler_mean':scale.mean_.tolist(),'scaler_scale':scale.scale_.tolist(),
          'SHAP_phi':phi.tolist(),'classes':m.classes_.tolist()})
        fits[key]={'fid':fid,'hs':hs,'ids':ids,'scale':scale,'z':z,'y':y,'m':m,'phi':phi,'c':c,'seed':seed}
        return fits[key]
    def chosen(name,fit,k,method,seed):
        return initial[name,seed][:k] if method==families[0] else select(fit['phi'],fit['c'],k,method)
    def prediction(name,fit,cols,t):
        cols=np.sort(np.asarray(cols,int));key=(fit['fid'],tuple(cols));seed=fit['seed']
        if key not in models:
            models[key]=fit['m'] if len(cols)==data[name]['M'] else rf(fit['z'][:,cols],fit['y'],seed)
        u=data[name]['units'][t];z=fit['scale'].transform(u['X']);pr=models[key].predict(z[:,cols]).astype(np.int16)
        return pr,cols
    def retain(key,name,t,fit,cols,pr,stage,w,seed,k,method):
        u=data[name]['units'][t]
        assert max(fit['hs'])<t and not np.intersect1d(fit['ids'],u['ids']).size
        assert key+'_pred' not in arrays
        arrays[key+'_pred']=pr;arrays[key+'_y']=u['y'].astype(np.int16);arrays[key+'_row']=u['ids']
        score=ba(u['y'],pr)
        meta.append({'key':key,'dataset':name,'unit':t,'stage':stage,'window':w,'seed':seed,'K':k,
          'method':method,'fit_id':fit['fid'],'sensors_1based':(cols+1).tolist(),'balanced_accuracy':score})
        return score
    common_targets={}
    for name,ds in data.items():
        starts=min(ds['units']); eligible_by_w={}
        for w in windows:
            eligible_by_w[w]=[t for t in ds['targets'] if complete(ds,t) and eligible_inner(ds,list(range(max(starts,t-w),t)))]
        common_targets[name]=sorted(set.intersection(*(set(v) for v in eligible_by_w.values())))
    (out/'comparison_targets_before_fit.json').write_text(json.dumps(common_targets,indent=2),encoding='utf-8')
    started=time.perf_counter()
    for name,ds in data.items():
        for seed in seeds:
            ref=fitted(name,ds['reference'],ds['reference_end']+1,seed,True)
            initial[name,seed]=np.argsort(-ref['phi'],kind='stable')
        for w in windows:
            for seed in seeds:
                for t in ds['targets']:
                    hs=list(range(max(min(ds['units']),t-w),t));fit=fitted(name,hs,t,seed);u=ds['units'][t]
                    scores={};cols_map={};key_map={}
                    pr,cols=prediction(name,fit,np.arange(ds['M']),t)
                    key=f'o_{name}_W{w}_S{seed}_T{t}_all'
                    all_ba=retain(key,name,t,fit,cols,pr,'outer',w,seed,ds['M'],'historical_all')
                    outer.append({'dataset':name,'window':w,'seed':seed,'unit':t,'unit_label':u['label'],
                      'K':ds['M'],'method':'historical_all','balanced_accuracy':all_ba,'prediction_key':key,
                      'complete_classes':complete(ds,t)})
                    for k in ds['K']:
                        for method in families:
                            pr,cols=prediction(name,fit,chosen(name,fit,k,method,seed),t)
                            key=f'o_{name}_W{w}_S{seed}_T{t}_K{k}_{method}'
                            b=retain(key,name,t,fit,cols,pr,'outer',w,seed,k,method)
                            scores[k,method]=b;cols_map[k,method]=cols;key_map[k,method]=key
                            outer.append({'dataset':name,'window':w,'seed':seed,'unit':t,'unit_label':u['label'],
                              'K':k,'method':method,'balanced_accuracy':b,'prediction_key':key,
                              'complete_classes':complete(ds,t),'sensors_1based':json.dumps((cols+1).tolist())})
                    vals=eligible_inner(ds,hs);vs={k:{m:[] for m in families} for k in ds['K']}
                    for v in vals:
                        ih=[h for h in hs if h<v];vf=fitted(name,ih,v,seed)
                        for k in ds['K']:
                            for method in families:
                                pr,cols=prediction(name,vf,chosen(name,vf,k,method,seed),v)
                                key=f'i_{name}_W{w}_S{seed}_T{t}_V{v}_K{k}_{method}'
                                b=retain(key,name,v,vf,cols,pr,'inner',w,seed,k,method);vs[k][method].append(b)
                                inner_rows.append({'dataset':name,'window':w,'seed':seed,'outer_unit':t,
                                  'validation_unit':v,'K':k,'method':method,'balanced_accuracy':b,'prediction_key':key})
                    for k in ds['K']:
                        picks={};eligible=[families[0]];gains={};means={}
                        if vals:
                            means={m:float(np.mean(vs[k][m])) for m in families}
                            for m in families[1:]:
                                dg=np.array(vs[k][m])-np.array(vs[k][families[0]]);gains[m]=dg.tolist()
                                if dg.mean()>=plan['gate_threshold_mean_BA_gain']-1e-12 and dg.min()>=-1e-12:eligible.append(m)
                            unrestricted=max(families,key=lambda m:means[m])
                            pick=families[0]
                            for m in eligible:
                                if means[m]>means[pick]+1e-12:pick=m
                        else:pick=unrestricted=families[0]
                        for policy,m in [('gate_primary_002',pick),('unrestricted_validation_max',unrestricted)]:
                            cols=cols_map[k,m];b=scores[k,m];fixed=scores[k,families[0]]
                            gates.append({'dataset':name,'window':w,'seed':seed,'unit':t,'unit_label':u['label'],
                              'K':k,'policy':policy,'gate_eligible':bool(vals),'complete_classes':complete(ds,t),
                              'common_target':t in common_targets[name],'chosen_family':m,
                              'changed_from_initial_subset':set(cols)!=set(initial[name,seed][:k]),
                              'balanced_accuracy':b,'fixed_BA':fixed,'SHAP_BA':scores[k,families[1]],
                              'diversity_BA':scores[k,families[2]],'all_BA':all_ba,'gain_vs_fixed':b-fixed,
                              'prediction_key':key_map[k,m],
                              'sensors_1based':json.dumps((cols+1).tolist())})
                            decisions.append({'dataset':name,'window':w,'seed':seed,'unit':t,'K':k,'policy':policy,
                              'history_units':hs,'validation_units':vals,'inner_scores':vs[k],
                              'candidate_gains':gains,'eligible_families':eligible,'chosen_family':m,
                              'outer_prediction_key':key_map[k,m],'uses_outer_outcomes':False})
                    pd.DataFrame(gates).to_csv(out/'gate_progress.csv',index=False,encoding='utf-8-sig')
                print(f'{name} W={w} seed={seed} complete; fits={len(traces)}, models={len(models)}, elapsed={time.perf_counter()-started:.0f}s',flush=True)
    pd.DataFrame(outer).to_csv(out/'outer_results.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(inner_rows).to_csv(out/'inner_results.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(gates).to_csv(out/'gate_results.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'predictions.npz',**arrays)
    for filename,obj in [('fit_trace.json',traces),('prediction_membership.json',meta),('gate_decisions.json',decisions)]:
        (out/filename).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    protocol={**freeze,'elapsed_seconds':time.perf_counter()-started,'fit_count':len(traces),'subset_fit_count':len(models),
      'initial_orders_1based':{f'{n}_seed{s}':(v+1).tolist() for (n,s),v in initial.items()},
      'prediction_vectors':len(meta),'gate_rows':len(gates),'outer_rows':len(outer),'inner_rows':len(inner_rows),
      'dataset_inventory':{n:[{'unit':i,'label':u['label'],'n':len(u['y']),'classes':np.unique(u['y']).tolist(),
        'ids':u['ids'].tolist()} for i,u in d['units'].items()] for n,d in data.items()}}
    (out/'experiment_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    print('COMPLETE',out,flush=True)

if __name__=='__main__':
    run(load_data(),HERE/'sensitivity_plan.json',HERE/'sensitivity')
