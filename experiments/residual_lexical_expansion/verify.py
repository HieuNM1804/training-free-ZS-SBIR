"""Independently check lexical admission and replay full and donor outcomes."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import zipfile

import numpy as np
import torch
from torch.nn.functional import normalize

HERE=Path(__file__).resolve().parent
ROOT=Path('/kaggle/working/clip-rank')
sys.path[:0]=[str(ROOT/'noun-role-contrast-v1'),str(ROOT/'text-retrieval-utility-v1')]
import reference_query as reference
from public_tasks import source_geometry


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify(split,base,fine):
    rep=json.loads((HERE/f'{split}.json').read_text())
    s=HERE/f'{split}-selections.pt';e=HERE/f'{split}-evidence.pt'
    assert sha(s)==rep['source_sha256'] and sha(e)==rep['evidence_sha256']
    select=torch.load(s,map_location='cpu',weights_only=True)
    ev=torch.load(e,map_location='cpu',weights_only=True)
    ids=select['ids']
    weights=select['weights'].numpy()
    assert np.all(weights>0) and np.allclose(weights.sum(1),1,atol=1e-12)
    sketch,photos,labels,target,coverage=reference.load_split(split)
    assert coverage==rep['coverage'] and reference.protocol()==rep['protocol'] and labels.equal(ev['labels'])
    for name in ('matched_context','matched_reversed','matched_flat'):
        m=ids['residual']<601
        assert (ids[name]<601).equal(m) and ids[name][m].equal(ids['residual'][m])
    sample=np.linspace(0,len(sketch)-1,64,dtype=int)
    u=source_geometry(sketch[sample],base)
    errors=[]
    exact_id_rows=0
    for row,index in enumerate(sample):
        coarse=ids['baseline'][index].cuda()
        matrix=base.atoms[coarse]
        gram=matrix@matrix.T
        projection=matrix.T@(torch.linalg.pinv(gram,hermitian=True)@(matrix@u[row]))
        cscore=matrix@u[row]
        threshold=cscore.min()
        current=fine@u[row]
        before=fine@projection
        pick=(current>threshold)&(before<=threshold)
        values=torch.cat((cscore,current.masked_fill(~pick,-torch.inf)))
        ranks=values.topk(8).indices
        word=torch.cat((coarse,torch.arange(601,601+len(fine),device=coarse.device)))[ranks]
        saved=ids['residual'][index].cuda()
        if word.equal(saved):
            exact_id_rows+=1
        else:
            coarse_index={int(n):j for j,n in enumerate(coarse.tolist())}
            recovered=torch.tensor([coarse_index[n] if n<601 else 8+n-601 for n in saved.tolist()],device=coarse.device)
            assert len(set(saved.tolist()))==8 and torch.allclose(values[recovered],values[ranks],rtol=0,atol=1e-12),(split,index)
        errors.append(float(np.abs((30*values[ranks]).softmax(0).cpu().numpy()-weights[index]).max()))
    assert max(errors)<1e-9
    base_ap=ev['aps']['baseline'].double().numpy()
    for name,data in ev['aps'].items():
        a=data.double().numpy()
        pr=ev['precisions'][name].double().numpy()
        assert np.isfinite(a).all() and pr.shape==a.shape==(len(sketch),)
        assert abs(rep['full'][name]['mAP']-a.mean())<2e-7
        assert abs(rep['full'][name]['precision']-pr.mean())<2e-7
        assert abs(rep['full'][name]['delta']-(a-base_ap).mean())<2e-11
    assert rep['checks']['original_evaluator_full_primary']
    d=ev['diagnostic']
    donors=d['donors']
    assert len(d['indices'])==len(d['indices'].unique())==rep['donor_diagnosis']['queries']
    assert torch.equal(d['labels'],labels[d['indices']])
    assert target[donors['same_class']].equal(d['labels']) and (target[donors['wrong_class']]!=d['labels']).all()
    if 'paired' in donors:
        assert split!='tuberlin' and len(donors['paired'].unique())==len(d['indices'])
        assert target[donors['paired']].equal(d['labels']) and (donors['paired']!=donors['same_class']).all()
    for i,removed in enumerate(d['excluded_gallery_rows']):
        assert all(int(v[i]) in removed.tolist() for v in donors.values())
    aps={n:x.numpy() for n,x in d['aps'].items()}
    for n,field in rep['donor_diagnosis']['factorial'].items():
        v=aps[n+'_visible']-aps['self_flat']
        r=aps[n+'_residual']-aps['self_flat']
        both=aps[n+'_both']-aps['self_flat']
        assert abs(r.mean()-field['change_when_only_orthogonal_component_is_replaced'])<1e-12
        assert abs((both-r-v).mean()-field['interaction'])<1e-12
        assert abs(both.mean()-field['marginal_visible']-field['marginal_residual'])<1e-12
    return dict(query_count=len(sketch),gallery_count=len(photos),independent_projection_rows=len(sample),exact_id_rows=exact_id_rows,
                max_gate_weight_error=max(errors),verified_eligible_and_privileged=True,
                official_full_primary=rep['full']['residual']['mAP'],delta=rep['full']['residual']['delta'])


@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    cfg=json.loads((reference.B/'config.json').read_text())
    assert all(sha(reference.B/n)==h for n,h in cfg['assets'].items())
    base=SimpleNamespace(**{k:v.double() for k,v in torch.load(reference.B/'constants.pt',map_location='cuda',weights_only=True).items() if not k.startswith('rotation_')})
    assert sha(HERE/'dictionary.pt')==json.loads((HERE/'dictionary.json').read_text())['sha256']
    fine=torch.load(HERE/'dictionary.pt',map_location='cuda',weights_only=True)['fine']
    names=['dictionary.json','bank.py','expansion.py','evaluate.py','donors.py','protocol.md','verify.py']
    for stage in ('bank','study'):
        manifest=json.loads((HERE/f'{stage}-manifest.json').read_text())
        assert all(sha(HERE/n)==h for n,h in manifest['hashes'].items())
        names.extend((stage+'-launch.json',stage+'-manifest.json'))
        for job in json.loads((HERE/f'{stage}-launch.json').read_text())['jobs']:
            gpu=job['gpu'];status=f'{stage}-{gpu}-exit.json'
            assert json.loads((HERE/status).read_text())['exit_code']==0
            names.extend((status,f'{stage}-{gpu}.log'))
    result={}
    for s in ('sketchy_1','sketchy_2','tuberlin'):
        result[s]=verify(s,base,fine)
        names.extend((s+'.json',s+'-selections.pt',s+'-evidence.pt'))
    (HERE/'validation.json').write_text(json.dumps(result,indent=2));names.append('validation.json')
    manifest={n:sha(HERE/n) for n in names}
    with zipfile.ZipFile(HERE/'evidence.partial','w',zipfile.ZIP_DEFLATED) as z:
        for n in names:z.write(HERE/n,n)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    (HERE/'evidence.partial').replace(HERE/'evidence.zip')
    print('VERIFIED',json.dumps(result),sha(HERE/'evidence.zip'),flush=True)


if __name__=='__main__':
    main()
