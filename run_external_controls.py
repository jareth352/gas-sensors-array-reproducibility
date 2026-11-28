"""Prespecified equal-history controls for the primary external setting W6/S42."""
from pathlib import Path
import sys,json,hashlib,time,datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from prepare_airquality import load
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent;OUT=HERE/'external_controls';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'acs_revision_20261006_v6_mechanism_gate/analysis'))
from common import stacked,complete,rf,importance,correlation,select,descriptors,ba
plan_path=HERE/'external_plan.json';plan=json.loads(plan_path.read_text(encoding='utf-8'))
lock=OUT/'freeze_record.json'
assert not lock.exists(),'Use fresh output directory.'
lock.write_text(json.dumps({'before_fit_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'plan_sha256':hashlib.sha256(plan_path.read_bytes()).hexdigest(),
 'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2),encoding='utf-8')
ds=load()['airquality5'];M=ds['M'];seed=42;w=6
x,y,ids=stacked(ds,ds['reference']);scale=StandardScaler().fit(x);z=scale.transform(x);m=rf(z,y,seed)
phi,ix=importance(m,z,y,0,0);initial=np.argsort(-phi,kind='stable')
rng=np.random.default_rng(plan['random_permutation_seed']);orders=[rng.permutation(M) for _ in range(20)]
methods=['fixed_initial_SHAP','historical_SHAP','historical_RF_impurity','diversity_SHAP_l05','diversity_SHAP_l1','lowcorr_samefirst','random_subset']
rows=[];trace=[];arrays={};metas=[];start=time.perf_counter()
for t in ds['targets']:
    hs=list(range(max(0,t-w),t));x,y,ids=stacked(ds,hs);sc=StandardScaler().fit(x);z=sc.transform(x)
    full=rf(z,y,seed);phi,ix=importance(full,z,y,0,M);c,const=correlation(x);u=ds['units'][t];models={}
    trace.append({'unit':t,'history_units':hs,'history_rows':ids.tolist(),'scaler_mean':sc.mean_.tolist(),
      'scaler_scale':sc.scale_.tolist(),'SHAP_phi':phi.tolist(),'RF_impurity':full.feature_importances_.tolist()})
    def evaluate(cols,k,method,rid):
        cols=np.asarray(cols,int);canonical=tuple(int(i) for i in sorted(cols));fid=f'T{t}'
        if canonical not in models:models[canonical]=full if len(cols)==M else rf(z[:,list(canonical)],y,seed)
        pr=models[canonical].predict(sc.transform(u['X'])[:,list(canonical)]).astype(np.int16)
        key=f'c_T{t}_K{k}_{method}_R{rid}'
        arrays[key+'_pred']=pr;arrays[key+'_y']=u['y'].astype(np.int16);arrays[key+'_row']=u['ids']
        if k>1:desc=descriptors(phi,c,cols)
        else:desc={'mean_abs_corr':None,'max_abs_corr':None,'effective_rank':1.,'selected_SHAP_mass':float(phi[cols].sum())}
        record={'dataset':'airquality5','unit':t,'unit_label':u['label'],'K':k,'method':method,'random_id':rid,
          'complete_classes':complete(ds,t),'balanced_accuracy':ba(u['y'],pr),'accuracy':float(np.mean(u['y']==pr)),
          'prediction_key':key,'sensors_1based':json.dumps([i+1 for i in canonical]),**desc}
        rows.append(record);metas.append(record)
    evaluate(np.arange(M),M,'historical_all',-1)
    for k in ds['K']:
        for method in methods:
            for rid in range(20) if method=='random_subset' else [-1]:
                if method=='random_subset':cols=orders[rid][:k]
                elif method=='fixed_initial_SHAP':cols=initial[:k]
                elif method=='historical_RF_impurity':cols=np.argsort(-full.feature_importances_,kind='stable')[:k]
                else:cols=select(phi,c,k,method)
                evaluate(cols,k,method,rid)
    if (t-4)%10==0:print(f'external controls week {t}; elapsed {time.perf_counter()-start:.0f}s',flush=True)
pd.DataFrame(rows).to_csv(OUT/'control_results.csv',index=False,encoding='utf-8-sig')
np.savez_compressed(OUT/'predictions.npz',**arrays)
for name,obj in [('fit_trace.json',trace),('prediction_membership.json',metas)]:
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'experiment_protocol.json').write_text(json.dumps({'initial_order_1based':(initial+1).tolist(),
 'random_orders_1based':[(a+1).tolist() for a in orders],'rows':len(rows),'elapsed_seconds':time.perf_counter()-start},indent=2),encoding='utf-8')
print('EXTERNAL CONTROLS COMPLETE',len(rows),flush=True)
