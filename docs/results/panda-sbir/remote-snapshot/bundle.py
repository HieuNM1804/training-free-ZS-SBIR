from pathlib import Path
import json,hashlib,zipfile
import torch
from negative import fixture
P=Path('/kaggle/working/clip-rank');O=P/'panda-sbir-control'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
checks=dict(fixture=fixture());bank=torch.load(P/'drawing.pt',weights_only=True).cuda()
for split in ['sketchy_1','sketchy_2','tuberlin']:
    d=json.loads((O/(split+'.json')).read_text());x=torch.load(O/(split+'.pt'),weights_only=True)
    f=json.loads((O/(split+'-features.json')).read_text());raw=torch.load(O/(split+'-features.pt'),weights_only=True)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(x['selected'],old['selected']) and torch.equal(x['baseline_ap'],old['baseline_ap'])
    assert torch.equal(x['query_labels'],old['query_labels']) and torch.equal(x['gallery_labels'],old['gallery_labels'])
    expected=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    assert f['selected_paths']==expected and f['parameter_hash_before']==f['parameter_hash_after']
    original=raw['features'][:32].cuda();features=torch.cat((original[:,0],original[:,1]))
    replay_error=0.;logit_error=0.
    for name,offset in raw['offsets'][0].items():
        bias=offset.cuda();logits=100*((features-.6*bias)@bank.T)
        alternative=100*(features@bank.T)-.6*100*(bias@bank.T)
        logit_error=max(logit_error,float((logits-alternative).abs().max()))
        p=logits.softmax(-1);p=(p[:32]+p[32:])/2
        replay_error=max(replay_error,float((p.cpu()-raw['outputs'][name][:32]).abs().max()))
    assert replay_error==0 and logit_error<5e-5,(replay_error,logit_error)
    for name in d['reports']:assert abs(float(x[name+'_ap'].mean()*100)-d['reports'][name]['mAP'])<2e-5
    torch.save(raw['offsets'],O/(split+'-offsets.pt'))
    checks[split]=dict(checks=d['checks'],comparisons=d['comparisons'],output_replay_error=replay_error,independent_logit_error=logit_error,feature_sha256=hashlib.sha256((O/(split+'-features.pt')).read_bytes()).hexdigest())
    print(split,{k:round(v['mAP'],6) for k,v in d['reports'].items()},flush=True)
checks['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')}
(O/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.suffix in ['.json','.py','.log','.pt'] and not f.name.endswith('-features.pt'):z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())))
