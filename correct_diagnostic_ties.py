"""Repair only unrestricted diagnostic ties to match frozen v6 tolerance/order.

Primary gate was already correct. Decisions are rebuilt from past inner scores,
then linked to existing outer predictions. No future outcome selects a method.
Original tables and decisions are preserved, and primary rows must be identical.
"""
from pathlib import Path
import json,hashlib,shutil
import pandas as pd

HERE=Path(__file__).resolve().parent;FAM=['fixed_initial_SHAP','historical_SHAP','diversity_SHAP_l05']
def repair(folder):
    report=folder/'diagnostic_tie_repair.json'
    if report.exists():return
    gpath=folder/'gate_results.csv';dpath=folder/'gate_decisions.json'
    gate=pd.read_csv(gpath);decisions=json.loads(dpath.read_text(encoding='utf-8'))
    outer=pd.read_csv(folder/'outer_results.csv');protocol=json.loads((folder/'experiment_protocol.json').read_text(encoding='utf-8'))
    frozen_primary=gate[gate.policy=='gate_primary_002'].copy();changes=[]
    original_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [gpath,dpath]}
    for d in decisions:
        if d['policy']!='unrestricted_validation_max' or not d['validation_units']:continue
        means={m:sum(d['inner_scores'][m])/len(d['validation_units']) for m in FAM};pick=FAM[0]
        for m in FAM[1:]:
            if means[m]>means[pick]+1e-12:pick=m
        if pick==d['chosen_family']:continue
        # Choice is complete before any outer outcome is looked up.
        changes.append({'dataset':d['dataset'],'window':d['window'],'seed':d['seed'],'unit':d['unit'],'K':d['K'],
          'old_family':d['chosen_family'],'correct_family':pick,'past_inner_means':means,
          'future_outcomes_used_for_choice':False})
        r=outer[(outer.dataset==d['dataset'])&(outer.window==d['window'])&(outer.seed==d['seed'])&(outer.unit==d['unit'])&(outer.K==d['K'])&(outer.method==pick)].iloc[0]
        mask=(gate.dataset==d['dataset'])&(gate.window==d['window'])&(gate.seed==d['seed'])&(gate.unit==d['unit'])&(gate.K==d['K'])&(gate.policy==d['policy'])
        assert mask.sum()==1
        idx=gate.index[mask][0];initial=protocol['initial_orders_1based'][f'{d["dataset"]}_seed{d["seed"]}'][:d['K']]
        gate.loc[idx,'chosen_family']=pick;gate.loc[idx,'balanced_accuracy']=r.balanced_accuracy
        gate.loc[idx,'gain_vs_fixed']=r.balanced_accuracy-gate.loc[idx,'fixed_BA']
        gate.loc[idx,'sensors_1based']=r.sensors_1based
        gate.loc[idx,'changed_from_initial_subset']=set(json.loads(r.sensors_1based))!=set(initial)
        gate.loc[idx,'prediction_key']=r.prediction_key
        d['chosen_family']=pick;d['outer_prediction_key']=r.prediction_key
    pd.testing.assert_frame_equal(frozen_primary,gate[gate.policy=='gate_primary_002'])
    shutil.copy2(gpath,folder/'gate_results_before_diagnostic_tie_repair.csv')
    shutil.copy2(dpath,folder/'gate_decisions_before_diagnostic_tie_repair.json')
    gate.to_csv(gpath,index=False,encoding='utf-8-sig');dpath.write_text(json.dumps(decisions,ensure_ascii=False,indent=2),encoding='utf-8')
    report.write_text(json.dumps({'reason':'Unrestricted diagnostic Python max distinguished roundoff-only differences; frozen v6 uses 1e-12 tie tolerance and ordered fixed/SHAP/diverse priority.',
      'primary_gate_rows_unchanged':True,'repairs':changes,'original_sha256':original_hashes,
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},ensure_ascii=False,indent=2),encoding='utf-8')
    print(folder.name,'diagnostic tie repairs:',len(changes),'; primary gate unchanged',flush=True)
if __name__=='__main__':
    for name in ['sensitivity','external']:repair(HERE/name)
