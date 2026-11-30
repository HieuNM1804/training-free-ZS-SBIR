from pathlib import Path
import json,time,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'independent-cut-confirmation'

def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    splits=('sketchy_1','sketchy_2','tuberlin')
    while not all((O/(s+'.json')).exists() for s in splits):time.sleep(3)
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    verified={}
    for s in splits:
        r=json.loads((O/(s+'.json')).read_text());x=torch.load(O/(s+'.pt'),weights_only=True)
        source=P/'coupled-tree-inference-control'/(s+'.pt')
        assert hashlib.sha256(source.read_bytes()).hexdigest()==r['partition_source_sha256']
        old=torch.load(source,weights_only=True);sel=old['selected']
        assert torch.equal(x['query_labels'][sel],old['query_labels'])
        assert torch.equal(x['gallery_labels'],old['gallery_labels'])
        differences={}
        for name in ('baseline','budget','independent'):
            ap=x[name+'_ap'];precision=x[name+'_precision']
            assert torch.isfinite(ap).all() and ((ap>=0)&(ap<=1+1e-6)).all()
            assert len(ap)==r['queries'] and len(precision)==len(ap)
            check=r['checks'][name];assert check['ap_max_error']<2e-6 and check['precision_max_error']<2e-6
            difference=ap[sel]-old[name+'_ap']
            differences[name]=dict(pilot_ap_max_error=float(difference.abs().max()),
                pilot_mAP_difference=float(100*difference.mean()))
        verified[s]=dict(partition_hash_verified=True,label_order_verified=True,pilot_comparison=differences)
    report=dict(source_hashes_verified=True,full_metric_checks_passed=True,splits=verified)
    (O/'verification.json').write_text(json.dumps(report,indent=2))
    with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.is_file() and f.suffix in ('.json','.py','.pt','.log'):z.write(f,f.name)
    raw=(O/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
    (O/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta),flush=True)
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
