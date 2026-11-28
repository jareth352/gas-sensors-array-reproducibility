"""Separate reconstruction of predictions, historical membership and gate choices."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from prepare_airquality import load as load_external

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'acs_revision_20261006_v6_mechanism_gate/analysis'))
from common import load_data
DATA={**load_data(),**load_external()}
FAMILIES=['fixed_initial_SHAP','historical_SHAP','diversity_SHAP_l05']

def independent_BA(y,p):
    counts=[np.count_nonzero((y==c)&(p==c))/np.count_nonzero(y==c) for c in np.unique(y)]
    return float(sum(counts)/len(counts))
def independent_selector(phi,c,k,method,initial):
    ranking=sorted(range(len(phi)),key=lambda i:(-phi[i],i))
    if method==FAMILIES[0]:return sorted(initial[:k])
    if method==FAMILIES[1]:return sorted(ranking[:k])
    picked=[ranking[0]];relevance=phi/max(max(phi),1e-15)
    while len(picked)<k:
        choices=[]
        for i in range(len(phi)):
            if i in picked:continue
            penalty=max(abs(c[i,j]) for j in picked)
            choices.append((relevance[i]-.5*penalty,relevance[i],-i,i))
        picked.append(max(choices)[-1])
    return sorted(picked)

def audit(folder,plan_path):
    plan=json.loads(plan_path.read_text(encoding='utf-8'));prot=json.loads((folder/'experiment_protocol.json').read_text(encoding='utf-8'))
    freeze=json.loads((folder/'freeze_record.json').read_text(encoding='utf-8'))
    assert freeze['plan_sha256']==hashlib.sha256(plan_path.read_bytes()).hexdigest()
    assert freeze['runner_sha256']==hashlib.sha256((HERE/'run_sensitivity.py').read_bytes()).hexdigest()
    assert freeze['v6_common_sha256']==hashlib.sha256((ROOT/'acs_revision_20261006_v6_mechanism_gate/analysis/common.py').read_bytes()).hexdigest()
    traces=json.loads((folder/'fit_trace.json').read_text(encoding='utf-8'));trace={r['fit_id']:r for r in traces}
    meta=json.loads((folder/'prediction_membership.json').read_text(encoding='utf-8'))
    preds=np.load(folder/'predictions.npz');checked=0;max_error=0.;cc={};initial={}
    for r in traces:
        ds=DATA[r['dataset']];hs=r['history_units'];expected=np.concatenate([ds['units'][h]['ids'] for h in hs])
        assert np.array_equal(expected,r['history_rows'])
        assert set(r['explanation_rows']).issubset(set(expected))
        x=np.vstack([ds['units'][h]['X'] for h in hs]);mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-15]=1.
        assert np.allclose(mean,r['scaler_mean'],rtol=1e-9,atol=1e-9)
        assert np.allclose(scale,r['scaler_scale'],rtol=1e-9,atol=1e-9)
        with np.errstate(invalid='ignore',divide='ignore'):c=np.corrcoef(x.T)
        const=x.std(axis=0)<=1e-12;c=np.clip(np.nan_to_num(c,nan=1),-1,1);c[const,:]=1;c[:,const]=1;np.fill_diagonal(c,1)
        cc[r['fit_id']]=c
        if r['reference']:
            initial[r['dataset'],r['RF_seed']]=sorted(range(ds['M']),key=lambda i:(-r['SHAP_phi'][i],i))
    for r in meta:
        ds=DATA[r['dataset']];u=ds['units'][r['unit']];tr=trace[r['fit_id']];key=r['key'];hs=tr['history_units']
        y=preds[key+'_y'];p=preds[key+'_pred'];ids=preds[key+'_row']
        assert np.array_equal(y,u['y']) and np.array_equal(ids,u['ids']) and len(y)==len(p)
        assert set(tr['history_rows']).isdisjoint(set(ids)) and max(hs)<r['unit']
        if r['dataset']=='airquality5':
            assert max(DATA[r['dataset']]['units'][h]['last_timestamp'] for h in hs)<u['first_timestamp']
        error=abs(independent_BA(y,p)-r['balanced_accuracy']);max_error=max(max_error,error);assert error<1e-12
        cols=[i-1 for i in r['sensors_1based']];assert cols==sorted(cols) and len(set(cols))==r['K']
        assert tr['RF_seed']==r['seed']
        if r['method'] in FAMILIES:
            expected=independent_selector(np.array(tr['SHAP_phi']),cc[tr['fit_id']],r['K'],r['method'],initial[r['dataset'],r['seed']])
            assert cols==expected,(r,expected)
        checked+=1
    inner=pd.read_csv(folder/'inner_results.csv');outer=pd.read_csv(folder/'outer_results.csv');gate=pd.read_csv(folder/'gate_results.csv')
    decisions=json.loads((folder/'gate_decisions.json').read_text(encoding='utf-8'))
    for d in decisions:
        ds=DATA[d['dataset']];t=d['unit'];w=d['window'];s=d['seed'];k=d['K'];hs=list(range(max(min(ds['units']),t-w),t))
        assert d['history_units']==hs
        eligible=[]
        for v in hs:
            before=[h for h in hs if h<v]
            classes=sorted(np.unique(ds['units'][v]['y']).tolist())
            if not before or v<=ds['reference_end'] or classes!=ds['classes']:continue
            train_classes=sorted(set(np.concatenate([ds['units'][h]['y'] for h in before]).tolist()))
            if train_classes==ds['classes']:eligible.append(v)
        vals=eligible[-2:] if len(eligible)>=2 else [];assert d['validation_units']==vals
        sub=inner[(inner.dataset==d['dataset'])&(inner.window==w)&(inner.seed==s)&(inner.outer_unit==t)&(inner.K==k)]
        scores={m:sub[sub.method==m].set_index('validation_unit').reindex(vals).balanced_accuracy.tolist() for m in FAMILIES}
        for m in FAMILIES:assert np.allclose(scores[m],d['inner_scores'][m],atol=1e-12)
        pick=FAMILIES[0];qualifying=[pick]
        if vals:
            means={m:sum(scores[m])/len(vals) for m in FAMILIES}
            for m in FAMILIES[1:]:
                gains=np.array(scores[m])-np.array(scores[FAMILIES[0]])
                if gains.mean()>=.02-1e-12 and np.min(gains)>=-1e-12:qualifying.append(m)
            choices=qualifying if d['policy']=='gate_primary_002' else FAMILIES
            for m in choices:
                if means[m]>means[pick]+1e-12:pick=m
        assert qualifying==d['eligible_families'] and pick==d['chosen_family'], {'dataset':d['dataset'],'W':w,'seed':s,'unit':t,'K':k,'policy':d['policy'],'expected':pick,'recorded':d['chosen_family'],'means':means if vals else {},'qualifying':qualifying}
        row=gate[(gate.dataset==d['dataset'])&(gate.window==w)&(gate.seed==s)&(gate.unit==t)&(gate.K==k)&(gate.policy==d['policy'])].iloc[0]
        assert row.chosen_family==pick and row.prediction_key==d['outer_prediction_key']
        rec=outer[(outer.dataset==d['dataset'])&(outer.window==w)&(outer.seed==s)&(outer.unit==t)&(outer.K==k)&(outer.method==pick)].iloc[0]
        assert abs(rec.balanced_accuracy-row.balanced_accuracy)<1e-12
    return gate,{'prediction_vectors':checked,'fit_histories':len(traces),'gate_decisions':len(decisions),
      'maximum_BA_reconstruction_error':max_error,'canonical_order':True,'strictly_past_fit_and_inner_validation':True,
      'scaler_and_selection_membership_reconstructed':True,'gate_choices_reconstructed':True,'freeze_hashes_match':True}

def summarize(gate):
    records=[]
    scopes=['eligible_complete_targets','common_eligible_complete_targets','all_complete_targets_with_fallback','all_observed_class_targets_with_fallback']
    for scope in scopes:
        if scope=='eligible_complete_targets':part=gate[gate.gate_eligible&gate.complete_classes]
        elif scope=='common_eligible_complete_targets':part=gate[gate.common_target]
        elif scope=='all_complete_targets_with_fallback':part=gate[gate.complete_classes]
        else:part=gate
        for (name,k,w,s,policy),g in part.groupby(['dataset','K','window','seed','policy']):
            records.append({'dataset':name,'K':k,'window':w,'seed':s,'policy':policy,'scope':scope,'n_targets':len(g),
              'mean_BA':g.balanced_accuracy.mean(),'fixed_BA':g.fixed_BA.mean(),'SHAP_BA':g.SHAP_BA.mean(),
              'diversity_BA':g.diversity_BA.mean(),'all_BA':g.all_BA.mean(),'gain_vs_fixed':g.gain_vs_fixed.mean(),
              'gain_vs_SHAP':(g.balanced_accuracy-g.SHAP_BA).mean(),
              'gain_vs_diversity':(g.balanced_accuracy-g.diversity_BA).mean(),
              'harmed_units':int((g.gain_vs_fixed<-1e-12).sum()),'improved_units':int((g.gain_vs_fixed>1e-12).sum()),
              'maximum_loss':float(min(0,g.gain_vs_fixed.min())),'changed_subsets':int(g.changed_from_initial_subset.sum()),
              'chosen_fixed':int((g.chosen_family==FAMILIES[0]).sum()),'chosen_SHAP':int((g.chosen_family==FAMILIES[1]).sum()),
              'chosen_diversity':int((g.chosen_family==FAMILIES[2]).sum())})
    return pd.DataFrame(records)

if __name__=='__main__':
    results={};gates=[]
    for name,plan in [('sensitivity','sensitivity_plan.json'),('external','external_plan.json')]:
        gate,check=audit(HERE/name,HERE/plan);gates.append(gate);results[name]=check
    g=pd.concat(gates,ignore_index=True);g.to_csv(HERE/'all_gate_results.csv',index=False,encoding='utf-8-sig')
    summary=summarize(g);summary.to_csv(HERE/'sensitivity_summary.csv',index=False,encoding='utf-8-sig')
    # Exact recovery of the earlier W6/S42 v6 protocol, not a loose average match.
    new=pd.read_csv(HERE/'sensitivity/outer_results.csv');old=pd.read_csv(ROOT/'acs_revision_20261006_v6_mechanism_gate/analysis/mechanism_results.csv')
    npred=np.load(HERE/'sensitivity/predictions.npz');opred=np.load(ROOT/'acs_revision_20261006_v6_mechanism_gate/analysis/predictions.npz')
    count=0
    for _,r in new[(new.window==6)&(new.seed==42)].iterrows():
        q=old[(old.dataset==r.dataset)&(old.unit==r.unit)&(old.K==r.K)&(old.method==r.method)&(old.classifier_seed==42)]
        assert len(q)==1
        assert np.array_equal(npred[r.prediction_key+'_pred'],opred[q.iloc[0].prediction_key+'_pred']);count+=1
    og=pd.read_csv(ROOT/'acs_revision_20261006_v6_mechanism_gate/analysis/gate_results.csv');ncount=0
    for _,r in g[(g.dataset!='airquality5')&(g.window==6)&(g.seed==42)].iterrows():
        q=og[(og.dataset==r.dataset)&(og.unit==r.unit)&(og.K==r.K)&(og.policy==r.policy)].iloc[0]
        assert q.chosen_family==r.chosen_family and abs(q.balanced_accuracy-r.balanced_accuracy)<1e-12;ncount+=1
    results['v6_reproduction']={'prediction_vectors_identical':count,'gate_rows_identical':ncount,'status':'PASS'}
    # External reference quantiles and exclusions independently recomputed from raw data.
    raw=pd.read_csv(HERE.parent/'data/uci360/raw/AirQualityUCI.csv',sep=';',decimal=',')
    plan=json.loads((HERE/'external_plan.json').read_text(encoding='utf-8'));cols=plan['raw_features']
    timestamp=pd.to_datetime(raw.Date.astype(str)+' '+raw.Time.astype(str),format='%d/%m/%Y %H.%M.%S',errors='coerce')
    q=raw[timestamp.notna() & np.isfinite(raw[cols+['CO(GT)']]).all(axis=1)&(raw[cols]>0).all(axis=1)&(raw['CO(GT)']>=0)].copy()
    stamps=timestamp.loc[q.index];q['unit']=((stamps-stamps.min().normalize()).dt.total_seconds()//604800).astype(int)
    cuts=np.quantile(q[q.unit.isin([0,1,2,3])]['CO(GT)'],[1/3,2/3],method='linear')
    processed=pd.read_csv(HERE.parent/'data/uci360/processed_hourly.csv');qc=json.loads((HERE.parent/'data/uci360/preprocessing_qc.json').read_text(encoding='utf-8'))
    assert len(q)==len(processed)==qc['valid_model_rows']
    assert np.allclose(cuts,qc['CO_cutoffs_mg_m3'])
    assert np.array_equal(np.searchsorted(cuts,processed['CO(GT)'],side='left'),processed['class'])
    for key,value in json.loads((HERE/'external/source_freeze.json').read_text(encoding='utf-8'))['hashes'].items():
        assert hashlib.sha256((HERE.parent/key).read_bytes()).hexdigest()==value
    results['external_QC']={'valid_hours':len(q),'reference_only_cutoffs':cuts.tolist(),'actual_time_span':[str(timestamp.min()),str(timestamp.max())],
      'reference_analyzers_not_predictors':True,'weekly_disjointness':True,'source_and_preprocessing_hashes_match':True}
    # Verify all prespecified primary controls against external primary predictions.
    ctr=HERE/'external_controls';controls=pd.read_csv(ctr/'control_results.csv');cp=np.load(ctr/'predictions.npz');ep=np.load(HERE/'external/predictions.npz')
    eo=pd.read_csv(HERE/'external/outer_results.csv');control_count=0;consistency=0
    for _,r in controls.iterrows():
        assert abs(independent_BA(cp[r.prediction_key+'_y'],cp[r.prediction_key+'_pred'])-r.balanced_accuracy)<1e-12;control_count+=1
        if r.method in FAMILIES+['historical_all']:
            a=eo[(eo.window==6)&(eo.seed==42)&(eo.unit==r.unit)&(eo.K==r.K)&(eo.method==r.method)].iloc[0]
            assert np.array_equal(cp[r.prediction_key+'_pred'],ep[a.prediction_key+'_pred']);consistency+=1
    csum=[]
    for (k,m),p in controls[controls.complete_classes].groupby(['K','method']):
        per=p.groupby('unit')[['balanced_accuracy','accuracy']].mean()
        csum.append({'K':k,'method':m,'n_weeks':len(per),'mean_BA':per.balanced_accuracy.mean(),'mean_accuracy':per.accuracy.mean()})
    pd.DataFrame(csum).to_csv(HERE/'external_control_summary.csv',index=False,encoding='utf-8-sig')
    results['external_controls']={'prediction_vectors_checked':control_count,'primary_vectors_identical':consistency}
    results['status']='PASS';results['physical_fault_truth']=False;results['universal_safety_claim']=False
    results['independent_data_transfer_validation']=True;results['literal_same_gas_classification_task']=False
    (HERE/'integrity_audit.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(results,ensure_ascii=False,indent=2))
    print(summary[(summary.policy=='gate_primary_002')&(summary.window==6)&(summary.seed==42)&(summary.scope=='eligible_complete_targets')].to_string(index=False))
