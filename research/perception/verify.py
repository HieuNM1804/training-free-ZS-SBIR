"""Kaggle independent probability-equation and rank-metric checks."""
from pathlib import Path
import sys,json,hashlib,time,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'perception-context-sbir'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load
from pilot import posterior

def metrics(q,g,ql,gl,split):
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
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    result={};banks={r:torch.load(O/(r+'-bank.pt'),weights_only=True) for r in ('drawing','photo')}
    for r in banks:
        meta=json.loads((O/(r+'-encode.json')).read_text())
        assert meta['bank_sha256']==hashlib.sha256((O/(r+'-bank.pt')).read_bytes()).hexdigest()
        assert meta['parameters_before']==meta['parameters_after']
    for split in ('sketchy_1','sketchy_2'):
        report=json.loads((O/(split+'.json')).read_text());saved=torch.load(O/(split+'.pt'),weights_only=True)
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
        sel=saved['selected'];q=q[sel].cuda();ql=ql[sel];g=g.cuda()
        assert [paths[i] for i in sel.tolist()]==report['selected_paths']
        d=banks['drawing'];p=banks['photo']
        qp,_=posterior(q.reshape(-1,512),d['bank'].cuda(),d['generic'].cuda());qp={k:v.reshape(len(q),2,601).mean(1) for k,v in qp.items()}
        gp,_=posterior(g,p['bank'].cuda(),p['generic'].cuda())
        qp['baseline']=(100*q@torch.load(P/'drawing.pt',weights_only=True).cuda().T).softmax(-1).mean(1)
        gp['baseline']=(100*g@torch.load(P/'photo.pt',weights_only=True).cuda().T).softmax(-1)
        rows={}
        for name in qp:
            ap,precision=metrics(qp[name],gp[name],ql,gl,split)
            ae=float((ap-saved[name+'_ap']).abs().max());pe=float((precision-saved[name+'_precision']).abs().max())
            assert ae<2e-6 and pe<2e-6,(split,name,ae,pe)
            rows[name]=dict(ap_max_error=ae,precision_max_error=pe)
        # Official implementation exponentiates and explicitly divides sums.
        # Compare it in float64 on real logits with stable inference, without overflow.
        x=q.reshape(-1,512)[:16];bank=d['bank'].cuda()
        logits=(100*x@bank.reshape(-1,512).T).reshape(len(x),601,16)
        precise=logits.double();raw=(precise/3).exp().sum(1);context=raw/raw.sum(1,keepdim=True)
        conditional=precise.exp();conditional/=conditional.sum(1,keepdim=True)
        direct=(conditional*context[:,None]).sum(2)
        stable=(logits.softmax(1)*(logits/3).logsumexp(1).softmax(1)[:,None]).sum(2)
        error=float((direct-stable.double()).abs().max());assert error<2e-6
        result[split]=dict(rows=rows,official_equation_max_error=error)
    result['source_hashes_verified']=True
    result['verification_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in O.iterdir():
            if f.is_file() and (f.suffix in ('.py','.json','.log') or (f.suffix=='.pt' and 'bank' not in f.name)):z.write(f,f.name)
    raw=(O/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
    (O/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta),flush=True)

if __name__=='__main__':main()
