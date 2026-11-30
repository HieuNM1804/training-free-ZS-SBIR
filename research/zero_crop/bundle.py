from pathlib import Path
import json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'zero-crop-size-control'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for split in ['sketchy_1','sketchy_2','tuberlin']:
    d=json.loads((O/(split+'.json')).read_text());x=torch.load(O/(split+'.pt'),weights_only=True)
    old=torch.load(P/'zero-sbir-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(x['entropy_ap'],old['selected_mean_ap']) and torch.equal(x['baseline_ap'],old['baseline_ap'])
    assert torch.equal(x['selected'],old['selected']) and torch.equal(x['query_labels'],old['query_labels']) and torch.equal(x['gallery_labels'],old['gallery_labels'])
    for i,indices in enumerate(x['indices']['random']):assert torch.equal(indices,torch.randperm(64,generator=torch.Generator().manual_seed(137+i))[:19])
    for name in d['reports']:assert abs(float(x[name+'_ap'].mean()*100)-d['reports'][name]['mAP'])<2e-5
    checks[split]=dict(replay_exact=True,random_selection_replay_exact=True,comparisons=d['comparisons'],checks=d['checks'],profile=d['profile'])
    print(split,json.dumps(d['comparisons']),flush=True)
checks['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')}
(O/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.suffix in ['.json','.py','.pt','.log']:z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())))
