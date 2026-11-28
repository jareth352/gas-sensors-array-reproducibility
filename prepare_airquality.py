"""Source QC and reference-only label definition, run before any external fits."""
from pathlib import Path
import json,hashlib,datetime
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
PLAN=HERE/'external_plan.json';RAW=ROOT/'data/uci360/raw/AirQualityUCI.csv';OUT=ROOT/'data/uci360'

def prepare():
    plan=json.loads(PLAN.read_text(encoding='utf-8'))
    d=pd.read_csv(RAW,sep=';',decimal=',');d['row_id']=np.arange(len(d))
    stamp=pd.to_datetime(d['Date'].astype(str)+' '+d['Time'].astype(str),format='%d/%m/%Y %H.%M.%S',errors='coerce')
    d['timestamp']=stamp; anchor=stamp.min().normalize()
    d['unit']=((stamp-anchor).dt.total_seconds()//(7*86400)).astype('Int64')
    cols=plan['raw_features'];valid=stamp.notna() & np.isfinite(d[cols+['CO(GT)']]).all(axis=1)
    valid &= (d[cols]>0).all(axis=1) & (d['CO(GT)']>=0)
    q=d[valid].sort_values(['timestamp','row_id']).copy();ref=q[q.unit.isin(plan['initial_reference_units'])]
    cutoffs=np.quantile(ref['CO(GT)'],[1/3,2/3],method='linear')
    assert 0<=cutoffs[0]<cutoffs[1] and not ref.empty
    q['class']=np.searchsorted(cutoffs,q['CO(GT)'].to_numpy(),side='left')
    q.unit=q.unit.astype(int)
    q[['row_id','timestamp','unit','CO(GT)','class']+cols].to_csv(OUT/'processed_hourly.csv',index=False,encoding='utf-8-sig')
    units=[]
    for u,p in q.groupby('unit'):
        units.append({'unit':int(u),'start':str(anchor+pd.Timedelta(days=7*u)),
          'end_exclusive':str(anchor+pd.Timedelta(days=7*(u+1))),
          'earliest_observed':str(p.timestamp.min()),'latest_observed':str(p.timestamp.max()),
          'n_valid_hours':len(p),'classes':p['class'].value_counts().sort_index().to_dict()})
    meta={'qc_utc_before_external_fit':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'plan_sha256':hashlib.sha256(PLAN.read_bytes()).hexdigest(),'raw_sha256':hashlib.sha256(RAW.read_bytes()).hexdigest(),
      'processed_sha256':hashlib.sha256((OUT/'processed_hourly.csv').read_bytes()).hexdigest(),
      'source_rows_including_empty':len(d),'valid_timestamp_rows':int(stamp.notna().sum()),'valid_model_rows':len(q),
      'invalid_or_missing_rows':len(d)-len(q),'duplicate_valid_timestamps':int(q.timestamp.duplicated(keep=False).sum()),
      'earliest_source_timestamp':str(stamp.min()),'latest_source_timestamp':str(stamp.max()),
      'anchor_midnight':str(anchor),'reference_hours':len(ref),'CO_cutoffs_mg_m3':cutoffs.tolist(),
      'reference_class_counts':q[q.unit.isin(plan['initial_reference_units'])]['class'].value_counts().sort_index().to_dict(),
      'units':units,'outcomes_inspected':False,
      'scope_note':'Source is a regression dataset; concentration strata were defined here prospectively using initial reference only. Source metadata time span must be checked against actual records.'}
    (OUT/'preprocessing_qc.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in meta.items() if k!='units'},ensure_ascii=False,indent=2),flush=True)
    return meta

def load():
    d=pd.read_csv(OUT/'processed_hourly.csv',parse_dates=['timestamp']);plan=json.loads(PLAN.read_text(encoding='utf-8'));units={}
    for u,q in d.groupby('unit'):
        units[int(u)]={'X':q[plan['raw_features']].to_numpy(float),'y':q['class'].to_numpy(int),
          'ids':q.row_id.to_numpy(int),'label':str(q.timestamp.min().date()),
          'first_timestamp':str(q.timestamp.min()),'last_timestamp':str(q.timestamp.max())}
    # Some entirely invalid weeks are absent; consecutive source unit keys are kept.
    assert list(units)==list(range(min(units),max(units)+1)), 'Empty whole weeks: adapt only missing-unit handling before fitting, never outcomes.'
    return {'airquality5':{'units':units,'M':5,'K':[1,2],'classes':[0,1,2],
      'reference':[0,1,2,3],'reference_end':3,'targets':list(range(4,max(units)+1))}}

if __name__=='__main__':prepare()
