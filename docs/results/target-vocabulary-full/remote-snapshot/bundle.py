from pathlib import Path
import sys,json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'target-vocabulary-full'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
from analysis import analyze
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
all_classes=json.loads((P/'sketchy/classes.json').read_text());verification={};analyses={}
for split in ['sketchy_1','sketchy_2','tuberlin']:
    r=json.loads((O/(split+'.json')).read_text());x=torch.load(O/(split+'.pt'),weights_only=True)
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',all_classes[split]);gpaths,gl,g=data.load('photo',all_classes[split])
    assert torch.equal(ql,x['query_labels']) and torch.equal(gl,x['gallery_labels'])
    assert hashlib.sha256(json.dumps(paths).encode()).hexdigest()==r['query_paths_sha256']
    assert hashlib.sha256(json.dumps(gpaths).encode()).hexdigest()==r['gallery_paths_sha256']
    assert r['parameter_hash_before']==r['parameter_hash_after']
    pilot=torch.load(P/'semantic-vocabulary-bottleneck'/(split+'.pt'),weights_only=True)
    previous=json.loads((P/'semantic-vocabulary-bottleneck'/(split+'.json')).read_text())
    current_vocabulary=dict(r['vocabulary']);prior_vocabulary=dict(previous['vocabulary'])
    information_change=dict(current=current_vocabulary.pop('additional_information'),prior=prior_vocabulary.pop('additional_information'))
    assert current_vocabulary==prior_vocabulary
    sel=pilot['selected'];assert torch.equal(ql[sel],pilot['query_labels'])
    replays={}
    for name,row in r['reports'].items():
        ap=x[name+'_ap'];assert len(ap)==len(paths) and torch.isfinite(ap).all()
        assert abs(float(ap.mean()*100)-row['mAP'])<2e-5
        delta=ap[sel]-pilot[name+'_ap']
        replays[name]=dict(pilot_subset_max_ap_error=float(delta.abs().max()),pilot_subset_mean_mAP_difference=float(delta.double().mean()*100))
    analyses[split]=analyze(x,all_classes[split],r['vocabulary']['missing'])
    verification[split]=dict(sample_identity=True,parameters_unchanged=True,vocabulary_content_replay_exact=True,information_metadata_change=information_change,pilot_subset=replays,metric_checks=r['checks'],bank_sha256=hashlib.sha256((O/(split+'-banks.pt')).read_bytes()).hexdigest())
    print(split,{k:round(v['mAP'],6) for k,v in r['reports'].items()},flush=True)
    del q,g
verification['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')}
(O/'verification.json').write_text(json.dumps(verification,indent=2));(O/'analysis.json').write_text(json.dumps(analyses,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.suffix in ['.json','.py','.pt','.log'] and not f.name.endswith('-banks.pt'):z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())))
