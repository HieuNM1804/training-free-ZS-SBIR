from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import torch

root = Path('/kaggle/working/clip-rank')
work = root / 'prompt-direction-v1-retry'
prior_dir = root / 'noun-role-contrast-v1'
rejected = root / 'prompt-direction-v1'
launch = json.loads((work / 'launch.json').read_text())
source = json.loads((work / 'source-manifest.json').read_text())
assert launch['commit'] == source['commit']
for index, job in enumerate(launch['jobs']):
    terminal = json.loads((work / f'worker-{index}.json').read_text())
    assert terminal == {'returncode': 0, 'splits': job['splits']}, terminal
    process = Path('/proc') / str(job['pid']) / 'stat'
    assert not process.is_file() or process.read_text().split()[2] == 'Z'
    assert json.loads((rejected / f'worker-{index}.json').read_text())['returncode'] == 1

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for name,digest in source['source'].items():
    assert sha(work/name)==digest,name

sizes = {'sketchy_1': (14179, 17100, 0, 100), 'sketchy_2': (12694, 12552, 200, 200),
         'tuberlin': (2130, 27262, 0, 100)}
verified = {}
for split, size in sizes.items():
    report=json.loads((work/f'{split}.json').read_text())
    assert (report['total_queries'],report['gallery'],report['map_k'],report['p_k'])==size
    assert report['queries']==1024 and not report['full_benchmark']
    assert report['score']=='text_query_cosine_with_native_rgb' and report['exact_baseline']
    assert all(not report[name] for name in ('training','gradients','augmentation','gallery_text_scores'))
    assert report['checks']['baseline_text_query']<1e-7
    assert max(v for k,v in report['checks'].items() if k!='baseline_text_query')<3e-10
    data=work/f'{split}-evidence.pt'
    assert sha(data)==report['evidence_sha256']
    values=torch.load(data,map_location='cpu',weights_only=True)
    reference=torch.load(prior_dir/data.name,map_location='cpu',weights_only=True)
    for name,other in (('indexes','indices'),('labels','labels'),('words','ids'),('exact','truth')):
        assert values[name].equal(reference[other])
    assert values['aps']['baseline'].equal(reference['aps']['baseline'])
    assert values['precision']['baseline'].equal(reference['precisions']['baseline'])
    displacement={name:vector.numpy() for name,vector in values['displacement'].items()}
    angle_error=float(np.max(np.abs(displacement['protected']-displacement['equal_angle'])))
    assert angle_error<3e-10
    targets=values['exact'].numpy()
    include=(values['words'].numpy()==targets[:,None]).any(1)
    masks=dict(all=np.ones_like(include),included=include,omitted=(targets>=0)&~include,absent=targets<0)
    before=values['margins']['baseline'].numpy()
    base=values['aps']['baseline'].numpy().astype(np.float64)
    primary=values['aps']['protected'].numpy().astype(np.float64)
    max_error=0.
    for name,entry in report['results'].items():
        current=values['aps'][name].numpy().astype(np.float64)
        precision=values['precision'][name].numpy().astype(np.float64)
        for key,value in dict(mAP=current.mean(),precision=precision.mean(),delta=(current-base).mean()).items():
            max_error=max(max_error,abs(entry[key]-value))
        margins=values['margins'][name].numpy()
        for key,valid in masks.items():
            group=report['fixed_pairs'][name][key]
            assert group['count']==int(valid.sum())
            assert group['repairs']==int((valid&(before<0)&(margins>0)).sum())
            assert group['harms']==int((valid&(before>0)&(margins<0)).sum())
            if valid.any():
                assert abs((margins-before)[valid].mean()-group['mean_margin_change'])<1e-10
            else:
                assert group['mean_margin_change'] is None
    pair=report['fixed_pairs']['protected']['included']
    assert report['gate_passed']==(all(report['results']['protected']['mAP']>
        report['results'][k]['mAP'] for k in ('baseline','unprotected','public_axis','equal_angle'))
        and pair['repairs']>pair['harms'])
    assert max_error<1e-7,max_error
    verified[split]=dict(max_aggregate_error=max_error,equal_angle_replay_error=angle_error,
                         exact_baseline=True,covered_fixed_pair_counts_replayed=True,
                         covered_AP_effect=float((primary-base)[include].mean()),
                         two_ranking_diagnostic_ceiling=float((np.maximum(primary,base)-base).mean()),
                         gate=report['gate_passed'])
(work/'validation.json').write_text(json.dumps(verified,indent=2))
print('VERIFIED',json.dumps(verified),flush=True)
files=[p for p in work.iterdir() if p.suffix in {'.py','.pt','.json','.log','.md'}]
files.extend(p for p in rejected.iterdir() if p.suffix in {'.log','.json'})
destination=root/'prompt-direction-v1-evidence.zip'
with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as archive:
    for path in files: archive.write(path,str(path.relative_to(root)))
    archive.writestr('manifest.json',json.dumps({str(path.relative_to(root)):sha(path) for path in files},indent=2))
print('ARCHIVED',destination.stat().st_size,sha(destination))
