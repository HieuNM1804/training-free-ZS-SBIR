from pathlib import Path
import json,hashlib,zipfile
import torch
from voting import Voter,fixture
P=Path('/kaggle/working/clip-rank/zero-sbir-control')
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
checks=dict(fixture=fixture());voter=Voter(torch.load(P.parent/'drawing.pt',weights_only=True).cuda())
for split in ['sketchy_1','sketchy_2','tuberlin']:
    d=json.loads((P/(split+'.json')).read_text());x=torch.load(P/(split+'.pt'),weights_only=True)
    f=json.loads((P/(split+'-features.json')).read_text());raw=torch.load(P/(split+'-features.pt'),weights_only=True)
    old=torch.load(P.parent/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(x['selected'],old['selected'][:256]) and torch.equal(x['baseline_ap'],old['baseline_ap'][:256])
    assert torch.equal(x['query_labels'],old['query_labels'][:256]) and torch.equal(x['gallery_labels'],old['gallery_labels'])
    expected=json.loads((P.parent/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths'][:256]
    assert f['selected_paths']==expected and f['parameter_hash_before']==f['parameter_hash_after']
    maximum=0.
    for index in range(4):
        result,diag=voter(raw['features'][index].cuda())
        for name,value in result.items():maximum=max(maximum,float((value.cpu()-raw['outputs'][name][index]).abs().max()))
        assert torch.equal(diag['order'],raw['diagnostics'][index]['order'])
    assert maximum==0
    for name in d['reports']:
        assert abs(float(x[name+'_ap'].mean()*100)-d['reports'][name]['mAP'])<2e-5
    areas=raw['crops'][:,:,2].float()*raw['crops'][:,:,3].float();fractions=areas/areas[:,:1]
    selected=torch.stack([z['order'][:19] for z in raw['diagnostics']]);remaining=torch.stack([z['order'][19:] for z in raw['diagnostics']])
    diagnostics=dict(diagnostics=raw['diagnostics'],crops=raw['crops'],selected=raw['selected'])
    torch.save(diagnostics,P/(split+'-diagnostics.pt'))
    checks[split]=dict(checks=d['checks'],comparisons=d['comparisons'],voting_replay_error=maximum,tied_queries=f['tied_queries'],fallback_events=f['fallback_events'],selected_mean_crop_fraction=float(fractions.gather(1,selected).mean()),remaining_mean_crop_fraction=float(fractions.gather(1,remaining).mean()),feature_sha256=hashlib.sha256((P/(split+'-features.pt')).read_bytes()).hexdigest())
    print(split,{k:round(v['mAP'],6) for k,v in d['reports'].items()},flush=True)
checks['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('*.py')}
(P/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(P/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.iterdir()):
        if f.suffix in ['.json','.py','.log','.pt'] and not f.name.endswith('-features.pt'):z.write(f,f.name)
raw=(P/'evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())))
