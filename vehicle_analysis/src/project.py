from pathlib import Path
import datetime, hashlib, json

ROOT = Path(__file__).resolve().parents[1]
VEHICLES = ['D_sedan','D_suv','D_mpv']
CONTROLLERS = ['OFF','BPC','SMC','PIB']
VARIANTS = {
    'native':dict(tire_transition='native'),
    'c080':dict(tire_cornering_scale=.8), 'c120':dict(tire_cornering_scale=1.2),
    'r080':dict(tire_relaxation_scale=.8), 'r120':dict(tire_relaxation_scale=1.2),
}
def read(rel): return json.loads((ROOT/rel).read_text(encoding='utf-8'))
def write(rel, obj):
    p=ROOT/rel; p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
