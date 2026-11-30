from pathlib import Path
import json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'chils-sbir-control'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for split in ('sketchy_1','sketchy_2','tuberlin'):
    d=json.loads((O/(split+'.json')).read_text());x=torch.load(O/(split+'.pt'),weights_only=True)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(x['selected'],old['selected'])
    assert torch.equal(x['query_labels'],old['query_labels']) and torch.equal(x['gallery_labels'],old['gallery_labels'])
    replay=float((x['baseline_ap']-old['baseline_ap']).abs().max());assert replay<2e-6
    comparisons={};classes=x['query_labels'].unique()
    for name in ('double_scale','chils','child_only','permuted'):
        ap=x[name+'_ap'];pr=x[name+'_precision'];delta=(ap-x['baseline_ap'])*100
        assert len(ap)==768 and torch.isfinite(ap).all() and ((ap>=0)&(ap<=1+1e-6)).all()
        assert abs(float(ap.mean()*100)-d['reports'][name]['mAP'])<2e-5
        macro=torch.stack([delta[x['query_labels']==c].mean() for c in classes])
        idx=torch.randint(len(macro),(10000,len(macro)),generator=torch.Generator().manual_seed(137))
        comparisons[name]=dict(query_delta=float(delta.mean()),class_macro=float(macro.mean()),
            class_bootstrap_95=macro[idx].mean(1).quantile(torch.tensor([.025,.975])).tolist(),per_class=macro.tolist())
    assert d['mapping']['children']==3980
    checks[split]=dict(map_sha256=d['mapping']['map_sha256'],query_order=True,baseline_replay=replay,checks=d['checks'],comparisons=comparisons)
    print(split,{k:round(v['mAP'],6) for k,v in d['reports'].items()},flush=True)
(O/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.is_file() and f.suffix in ('.json','.py','.pt','.log'):z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(O/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))