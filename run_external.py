"""External seed/window verification. Frozen plan precedes any predictive fitting."""
from pathlib import Path
import hashlib,json,datetime
from prepare_airquality import load
from run_sensitivity import run
HERE=Path(__file__).resolve().parent
OUT=HERE/'external';OUT.mkdir(exist_ok=True)
source_files=[HERE/'external_plan.json',HERE/'prepare_airquality.py',HERE/'run_external.py',
 HERE.parent/'data/uci360/raw/AirQualityUCI.csv',HERE.parent/'data/uci360/preprocessing_qc.json',
 HERE.parent/'data/uci360/processed_hourly.csv']
record={'before_fit_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'hashes':{str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}}
manifest=OUT/'source_freeze.json'
assert not manifest.exists(),'Use a fresh output directory for a new run.'
manifest.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
run(load(),HERE/'external_plan.json',HERE/'external')
