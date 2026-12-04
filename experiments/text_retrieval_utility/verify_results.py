"""Replay the public decision, full KD results, and controls with the archived evidence."""
from pathlib import Path
import hashlib
import json
import sys
import zipfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=Path('/kaggle/working/clip-rank')
sys.path.insert(0,str(ROOT/'noun-role-contrast-v1'))
import reference_query as reference


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def verify(split, public):
    report=json.loads((HERE/f'{split}.json').read_text())
    af=HERE/f'{split}-actions.pt'
    ef=HERE/f'{split}-evaluation.pt'
    assert report['actions_sha256']==sha(af) and report['evaluation_sha256']==sha(ef)
    act=torch.load(af,map_location='cpu',weights_only=True)
    ev=torch.load(ef,map_location='cpu',weights_only=True)
    choices={k:v.numpy() for k,v in act['choices'].items()}
    extra=act['diagnostics']
    witnesses=extra['witnesses'].numpy()
    w=extra['fine_weights'].numpy()
    base=extra['public_origin_AP'].numpy()
    assert np.allclose(w.sum(1),1) and np.all(w>0)
    table=public['singleton_AP'].numpy().T
    ids=extra['ids'].numpy()
    check_names=('full','within_eight','expected_only','within_expected')
    errors={name:0. for name in check_names}
    for left in range(0,len(ids),64):
        part=slice(left,left+64)
        tasks=table[witnesses[part]]
        delta=tasks-base[part,:,None]
        average=np.einsum('bkw,bk->bw',delta,w[part])
        for name in check_names:
            score=average.copy()
            if name in ('full','within_eight'):
                score[(delta<0).any(axis=1)]=-np.inf
            chosen=choices[name][part]
            actual=np.where(chosen>=0,score[np.arange(len(chosen)),np.maximum(0,chosen)],0.)
            if name in ('within_eight','within_expected'):
                assert np.all((chosen<0)|(ids[part]==chosen[:,None]).any(axis=1))
                score=np.take_along_axis(score,ids[part],axis=1)
            best=np.maximum(0,score.max(axis=1))
            errors[name]=max(errors[name], float(np.abs(best-actual).max()))
    assert max(errors.values())<1e-11,errors
    hist=ROOT/'shape-lexical-diagnosis-v1'/f'{split}-table.pt'
    assert sha(hist)==report['prior_AP_sha256']
    hist=torch.load(hist,map_location='cpu',weights_only=True)
    labels=ev['labels'].numpy()
    for name,choice in choices.items():
        for column, values, key in (('ap',hist['word_class_ap'],'mAP'),('precision',hist['word_class_precision'],'precision')):
            b=ev[column]['baseline'].numpy()
            expected=np.where(choice>=0,values.numpy()[labels,np.maximum(choice,0)],b)
            measured=ev[column][name].numpy()
            assert np.max(np.abs(expected-measured)) < 2e-5
            assert abs(measured.mean()-report['results'][name][key])<2e-10
    for k in ('baseline','full'):
        assert report['checks'][k+'_official_AP']<2e-5 and report['checks'][k+'_official_P']<2e-5
    assert report['checks']['original_KD_evaluator_full_primary']
    assert report['coverage']['sketch']['count']==len(labels)==report['queries']
    assert report['coverage']['photo']['count']==report['gallery']
    assert report['protocol']==reference.protocol()
    return dict(per_query_decision_max_error=errors,queries=len(labels),full_mAP=report['results']['full']['mAP'],
                full_precision=report['results']['full']['precision'],delta=report['results']['full']['delta_mAP'],
                source_sha=sha(af),evaluation_sha=sha(ef))


def main():
    torch.set_num_threads(2)
    names=['build_tasks.py','public_tasks.py','selector.py','evaluate.py','verify_results.py','protocol.md','construction.json',
           'build-manifest.json','experiment-manifest.json','build-launch.json','experiment-launch.json']
    for role in ('build','experiment'):
        manifest=json.loads((HERE/f'{role}-manifest.json').read_text())
        assert all(sha(HERE/n)==h for n,h in manifest['sha256'].items())
        for job in json.loads((HERE/f'{role}-launch.json').read_text())['jobs']:
            gpu=job['gpu']
            assert json.loads((HERE/f'{role}-worker-{gpu}.json').read_text())['code']==0
            names += [f'{role}-worker-{gpu}.json',f'{role}-{gpu}.log']
    assert sha(HERE/'public-tasks.pt')==json.loads((HERE/'construction.json').read_text())['public_tasks_sha256']
    public=torch.load(HERE/'public-tasks.pt',weights_only=True,map_location='cpu')
    reports={}
    for split in ('sketchy_1','sketchy_2','tuberlin'):
        reports[split]=verify(split,public)
        names.extend((f'{split}.json',f'{split}-actions.pt',f'{split}-evaluation.pt'))
    (HERE/'validation.json').write_text(json.dumps(reports,indent=2))
    names.append('validation.json')
    manifest={n:sha(HERE/n) for n in names}
    with zipfile.ZipFile(HERE/'evidence.partial','w',zipfile.ZIP_DEFLATED) as z:
        for n in names:z.write(HERE/n,n)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    (HERE/'evidence.partial').replace(HERE/'evidence.zip')
    print('VERIFIED_PUBLIC_AP',json.dumps(reports),'SHA',sha(HERE/'evidence.zip'),flush=True)


if __name__=='__main__':
    main()
