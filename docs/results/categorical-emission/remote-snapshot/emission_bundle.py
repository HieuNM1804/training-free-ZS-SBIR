from pathlib import Path
import json,hashlib,zipfile
import numpy as np
from scipy.special import xlogy
from scipy.spatial.distance import jensenshannon
P=Path('/kaggle/working/clip-rank/categorical-concept-control')
assert Path('/kaggle/working').is_dir()
d=json.loads((P/'emission-audit.json').read_text());check={}
for split,r in d.items():
    a=np.array(r['query_counts'],dtype=float);b=np.array(r['photo_counts'],dtype=float)
    assert a.shape==b.shape==(len(r['classes']),601)
    p=a/a.sum(1,keepdims=True);q=b/b.sum(1,keepdims=True);m=(p+q)/2
    independent=.5*(xlogy(p,p).sum(1)+xlogy(q,q).sum(1))-xlogy(m,m).sum(1)
    error=float(np.max(np.abs(independent-np.array(r['cross_js']))));assert error<1e-12
    rows=r['balanced'];cross=np.array([v['cross_js'] for v in rows]);within=(np.array([v['query_js'] for v in rows])+np.array([v['photo_js'] for v in rows]))/2
    gains=np.array([v['cross_merge_factor'] for v in rows]);delta=cross-within
    ix=np.random.default_rng(42).integers(len(delta),size=(2000,len(delta)))
    ci=np.quantile(delta[ix].mean(1),[.025,.975])
    check[split]=dict(independent_js_error=error,total_queries=int(a.sum()),total_gallery=int(b.sum()),balanced_classes=len(rows),balanced_cross_above_mean_within=int((delta>0).sum()),balanced_positive_merge=int((gains>1e-8).sum()),balanced_mean_js_excess=float(delta.mean()),balanced_mean_js_excess_bootstrap_ci95=ci.tolist(),bootstrap_replicates=2000)
    print(split,json.dumps(check[split]))
(P/'emission-verification.json').write_text(json.dumps(check,indent=2))
files=['emission_audit.py','emission_bundle.py','emission-audit.json','emission-verification.json']
hashes={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in files}
(P/'emission-manifest.json').write_text(json.dumps(hashes,indent=2))
with zipfile.ZipFile(P/'emission-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in files+['emission-manifest.json']:z.write(P/name,name)
raw=(P/'emission-evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())))
