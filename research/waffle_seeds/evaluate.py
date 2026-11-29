"""Fixed-seed pilot, with no selection of a winning descriptor seed."""
import json,sys,time,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'waffle-seed-robustness'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(1)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    q=q[ix].cuda();ql=ql[ix];g=g.cuda()
    a=torch.load(O/'drawing.pt',weights_only=True);b=torch.load(O/'photo.pt',weights_only=True)
    a['42']=torch.load(P/'waffle-sbir-prior-art/drawing.pt',weights_only=True)['words']
    b['42']=torch.load(P/'waffle-sbir-prior-art/photo.pt',weights_only=True)['words']
    ca=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    cb=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    def score(x,y):return evaluate((100*q@x.cuda().T).softmax(2).mean(1),(100*g@y.cuda().T).softmax(1),ql,gl,split)
    base=score(ca,cb)
    report={'split':split,'queries':len(q),'gallery':len(g),'baseline':summary(*base),'novelty':'low; seed robustness only','conditions':{}}
    rows={'indices':ix,'labels':ql,'baseline_ap':base[0],'baseline_p':base[1]}
    for seed in ('7','19','42','73','101'):
        ap,pr=score(a[seed],b[seed]);report['conditions'][seed]=summary(ap,pr,base[0])
        rows[seed+'_ap']=ap;rows[seed+'_p']=pr
        print(seed,report['conditions'][seed],flush=True)
    f=O/(split+'.pt');torch.save(rows,f)
    report['seconds']=time.time()-start;report['evidence_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
