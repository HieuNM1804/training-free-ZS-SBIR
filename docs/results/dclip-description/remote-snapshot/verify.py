"""Independent rank formula replay on the same offline Kaggle data."""
from pathlib import Path
import sys,json,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'dclip-description-control'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load
from pilot import posteriors,CONDITIONS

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
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    banks={r:torch.load(O/(r+'-bank.pt'),weights_only=True) for r in ('drawing','photo')}
    for r in banks:
        meta=json.loads((O/(r+'-encode.json')).read_text())
        assert meta['bank_sha256']==hashlib.sha256((O/(r+'-bank.pt')).read_bytes()).hexdigest()
        assert meta['parameters_before']==meta['parameters_after']
    result={}
    for split in ('sketchy_1','sketchy_2'):
        report=json.loads((O/(split+'.json')).read_text());saved=torch.load(O/(split+'.pt'),weights_only=True)
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
        sel=saved['selected'];q=q[sel].cuda();ql=ql[sel];g=g.cuda()
        assert [paths[i] for i in sel.tolist()]==report['selected_paths']
        qp=posteriors(q,banks['drawing'],torch.load(P/'drawing.pt',weights_only=True),True)
        gp=posteriors(g,banks['photo'],torch.load(P/'photo.pt',weights_only=True))
        rows={}
        for name,(qn,gn) in CONDITIONS.items():
            ap,precision=metric(qp[qn],gp[gn],ql,gl,split)
            ae=float((ap-saved[name+'_ap']).abs().max());pe=float((precision-saved[name+'_precision']).abs().max())
            assert ae<2e-6 and pe<2e-6,(split,name,ae,pe)
            rows[name]=dict(ap_max_error=ae,precision_max_error=pe)
        result[split]=rows
    result['source_hashes_verified']=True
    result['verification_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
