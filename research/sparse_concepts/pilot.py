"""SpLiCE-style control restricted to approved vocabulary and gallery means."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'sparse-concept-inversion'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary
from solver import solve,verify

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    verification=verify()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,pl,p=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    q=q[ix].cuda();ql=ql[ix];p=p.cuda()
    drawing=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    base=evaluate((100*q@drawing.T).softmax(2).mean(1),(100*p@photo.T).softmax(1),ql,pl,split)
    center=p.mean(0)
    cq=normalize(drawing-drawing.mean(0),dim=1);cp=normalize(photo-photo.mean(0),dim=1)
    zq=normalize(q-center,dim=2).flatten(0,1);zp=normalize(p-center,dim=1)
    report={'split':split,'queries':len(q),'gallery':len(p),'baseline':summary(*base),
            'solver_identity_error':verification,'prior_art_adaptation':True,
            'deviations':['601 approved nouns and existing two prompt banks','unlabeled gallery image mean instead of MSCOCO','OpenAI CLIP instead of OpenCLIP','no target sketch distribution mean'],
            'conditions':{}}
    rows={'indices':ix,'baseline_ap':base[0],'baseline_p':base[1]}
    for penalty in (.01,.05,.1,.2):
        a,qa=solve(zq,cq,penalty);b,pa=solve(zp,cp,penalty)
        a=a.reshape(len(q),2,-1).mean(1)
        for mode in ('coefficients','reconstruction'):
            if mode=='coefficients':u=normalize(a,dim=1);v=normalize(b,dim=1)
            else:u=normalize(a@cq,dim=1);v=normalize(b@cp,dim=1)
            ap,pr=evaluate(u,v,ql,pl,split);name=f'{mode}-{penalty}'
            report['conditions'][name]=dict(**summary(ap,pr,base[0]),query_solver=qa,gallery_solver=pa)
            rows[name+'_ap']=ap;rows[name+'_p']=pr
            print(name,report['conditions'][name],flush=True)
    O.mkdir(exist_ok=True);dest=O/f'{split}.pt';torch.save(rows,dest)
    report['seconds']=time.time()-start;report['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/f'{split}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
