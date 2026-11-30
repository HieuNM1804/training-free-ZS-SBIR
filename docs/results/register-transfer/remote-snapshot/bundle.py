from pathlib import Path
import json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank/test-time-register-control')
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
reports={}
for split in ['sketchy_1','sketchy_2','tuberlin']:
    x=torch.load(P/(split+'.pt'),weights_only=True);d=json.loads((P/(split+'.json')).read_text())
    n=x['norms'];mask=n>30
    assert n.shape==(128,50) and torch.isfinite(n).all()
    direct=torch.tensor([[float(v)>30 for v in row] for row in n.tolist()])
    assert torch.equal(direct,mask)
    assert not mask.any() and d['qualifying']==0
    assert torch.equal(x['scores'],torch.zeros_like(x['scores']))
    reports[split]=dict(maximum_norm=float(n.max()),median_patch_norm=float(n[:,1:].median()),
        qualifying_images=0,selected_patch_tokens=0,selected_cls_tokens=0,neuron_ranking=None,
        threshold_mask_replay=True,feature_error=d['feature_error'],parameter_hash=d['parameter_hash'],
        raw_sha256=hashlib.sha256((P/(split+'.pt')).read_bytes()).hexdigest())
    torch.save(dict(norms=n,selected=x['selected']),P/(split+'-compact.pt'))
    print(split,reports[split],flush=True)
(P/'verification.json').write_text(json.dumps(reports,indent=2))
with zipfile.ZipFile(P/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.iterdir()):
        if f.is_file() and (f.suffix in ['.json','.py','.log'] or f.name.endswith('-compact.pt')):z.write(f,f.name)
raw=(P/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(P/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))
