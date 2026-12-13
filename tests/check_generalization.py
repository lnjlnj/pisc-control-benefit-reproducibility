"""Compare complete generalization reruns with all archived scientific records."""
from pathlib import Path
import argparse,hashlib,json,gzip
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def compare_frame(new,old,name):
    assert list(new.columns)==list(old.columns),name+' columns'
    assert len(new)==len(old),name+' row count'
    maximum=0.0;numeric=0
    for c in new.columns:
        if pd.api.types.is_numeric_dtype(new[c]) and pd.api.types.is_numeric_dtype(old[c]):
            a=new[c].to_numpy(dtype=float);b=old[c].to_numpy(dtype=float)
            assert np.allclose(a,b,atol=1e-10,rtol=1e-10,equal_nan=True),name+' '+c
            finite=np.isfinite(a)&np.isfinite(b)
            maximum=max(maximum,float(np.max(abs(a[finite]-b[finite]))) if finite.any() else 0.0)
            numeric+=len(a)
        else:
            assert new[c].fillna('<NA>').astype(str).equals(old[c].fillna('<NA>').astype(str)),name+' '+c
    return {'file':name,'rows':len(new),'numeric_values':numeric,'max_absolute_difference':maximum}
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('output',type=Path);ap.add_argument('--summary-only',action='store_true');a=ap.parse_args()
    archived=ROOT/'data/generalization';checks=[]
    for name in ['interval_summary.csv','point_summary.csv','paired_mse_vs_primary.csv']:
        checks.append(compare_frame(pd.read_csv(a.output/name),pd.read_csv(archived/name),name))
    if not a.summary_only:
        for scope in ['rear','middle','front']:
            for name in ['interval_replays.csv','point_replays.csv']:
                raw=gzip.decompress((archived/scope/(name+'.gz')).read_bytes());fresh=(a.output/scope/name).read_bytes()
                if fresh==raw:
                    checks.append({'file':scope+'/'+name,'byte_identical':True,'sha256':hashlib.sha256(fresh).hexdigest(),'rows':fresh.count(b'\n')-1})
                else:
                    checks.append(compare_frame(pd.read_csv(a.output/scope/name),pd.read_csv(archived/scope/(name+'.gz')),scope+'/'+name))
    print(json.dumps({'status':'passed','checks':checks},indent=2))
if __name__=='__main__':main()
