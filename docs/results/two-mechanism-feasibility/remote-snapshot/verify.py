"""Replay all full-query rankings with an independent AP implementation."""
from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'two-mechanism-feasibility'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load
from banks import donor_mean

def metric(q,g,ql,gl,split):
    aps=[];ps=[];cut=200 if split=='sketchy_2' else len(g);pk=200 if split=='sketchy_2' else 100
    gl=gl.cuda();ql=ql.cuda()
    for lo in range(0,len(q),128):
        order=(q[lo:lo+128]@g.T).argsort(dim=1,descending=True)[:,:cut]
        hit=(gl[order]==ql[lo:lo+128,None]).float()
        aps.append(((hit.cumsum(1)/torch.arange(1,cut+1,device='cuda')*hit).sum(1)/hit.sum(1).clamp_min(1)).cpu())
        ps.append(hit[:,:pk].mean(1).cpu())
    return torch.cat(aps),torch.cat(ps)

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    while not (O/('full-'+split+'.json')).exists():time.sleep(3)
    meta=json.loads((O/('full-'+split+'.json')).read_text())
    assert hashlib.sha256((O/'full.py').read_bytes()).hexdigest()==meta['source_sha256']
    assert hashlib.sha256((O/(split+'-banks.pt')).read_bytes()).hexdigest()==meta['frozen_banks_sha256']
    source=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in source.items())
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes);q=q.cuda();g=g.cuda()
    assert hashlib.sha256(json.dumps(paths).encode()).hexdigest()==meta['query_paths_sha256']
    frozen=torch.load(O/(split+'-banks.pt'),weights_only=True);saved=torch.load(O/('full-'+split+'.pt'),weights_only=True)
    rows={}
    for name,bank in frozen['banks'].items():
        qp=(100*q@bank['drawing'].cuda().T).softmax(-1).mean(1);gp=(100*g@bank['photo'].cuda().T).softmax(-1)
        for suffix,photo in [('',gp),('_donor64',donor_mean(gp,frozen['neighbors'].cuda()))]:
            key=name+suffix;ap,precision=metric(qp,photo,ql,gl,split)
            ae=float((ap-saved[key+'_ap']).abs().max());pe=float((precision-saved[key+'_precision']).abs().max())
            assert ae<2e-6 and pe<2e-6,(key,ae,pe)
            rows[key]=dict(ap_max_error=ae,precision_max_error=pe)
    result=dict(split=split,queries=len(q),rows=rows,source_and_banks_verified=True)
    (O/('verify-'+split+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main(sys.argv[1])
