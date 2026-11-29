"""Separate descriptor direction from norm-induced temperature effects."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'waffle-sbir-prior-art'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    q=q[ix].cuda();ql=ql[ix];g=g.cuda()
    a=torch.load(O/'drawing.pt',weights_only=True);b=torch.load(O/'photo.pt',weights_only=True)
    ca=torch.load(P/'drawing.pt',weights_only=True).float();cb=torch.load(P/'photo.pt',weights_only=True).float()
    def score(x,y):
        return evaluate((100*q@x.cuda().T).softmax(2).mean(1),(100*g@y.cuda().T).softmax(1),ql,gl,split)
    base=score(ca,cb);result={'split':split,'baseline':summary(*base),'novelty':'diagnostic only','conditions':{}}
    rows={'indices':ix,'baseline_ap':base[0],'baseline_p':base[1]}
    for family in ('waffle','words'):
        na=a[family].norm(dim=1,keepdim=True);nb=b[family].norm(dim=1,keepdim=True)
        configs={'original':(a[family],b[family]),'native_global_norm':(ca*na.mean(),cb*nb.mean()),
                 'native_concept_norm':(ca*na,cb*nb),'descriptor_global_norm':(normalize(a[family],dim=1)*na.mean(),normalize(b[family],dim=1)*nb.mean())}
        result[family+'_mean_norm']=[na.mean().item(),nb.mean().item()]
        for name,(x,y) in configs.items():
            ap,pr=score(x,y);key=family+'-'+name
            result['conditions'][key]=summary(ap,pr,base[0]);rows[key+'_ap']=ap;rows[key+'_p']=pr
            print(key,result['conditions'][key],flush=True)
    dest=O/(split+'-norm.pt');torch.save(rows,dest)
    result['seconds']=time.time()-start;result['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/(split+'-norm.json')).write_text(json.dumps(result,indent=2))

if __name__=='__main__':main(sys.argv[1])
