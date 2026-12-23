"""Candidate-list sanity checks, not a proposed method or tuned fusion."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'causal-response-identification'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,_retrieval_metrics,summary

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);start=time.time()
    f=torch.load(O/f'{split}-features.pt',weights_only=True)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,pl,p=load('photo',classes)
    q=q[f['indices']].cuda();ql=ql[f['indices']];p=p.cuda()
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    ranks=((100*q@t.T).softmax(2).mean(1)@(100*p@u.T).softmax(1).T).argsort(1,descending=True)
    cutoff=200 if split=='sketchy_2' else len(p)
    levels=torch.linspace(.75,-.75,cutoff)
    ordered=torch.stack((levels,(1-levels.square()).sqrt()),1)
    def score(order):
        rows=[]
        for i,row in enumerate(order[:,:cutoff].cpu()):
            a,b,_,_=_retrieval_metrics(torch.tensor([[1.,0.]]),ordered,ql[i:i+1],pl[row],split)
            rows.append(torch.tensor([a,b]))
        return torch.stack(rows).T
    base=score(ranks);records={};evidence={'baseline_ap':base[0],'baseline_p':base[1]}
    a=f['query'].cuda();b=f['gallery'].cuda();da=a[:,1:]-a[:,:1];db=b[:,1:]-b[:,:1]
    for name,x,y in [('native',a[:,0],b[:,0]),('response',da,db),('mean',da.mean(1),db.mean(1)),('centered',da-da.mean(1,keepdim=True),db-db.mean(1,keepdim=True)),('permuted',da,db.roll(1,1))]:
        x=normalize(x.flatten(1),dim=1);y=normalize(y.flatten(1),dim=1)
        for k in (200,1000):
            candidate=ranks[:,:k];out=ranks.clone()
            values=torch.stack([(x[i]*y[candidate[i]]).sum(-1) for i in range(len(x))])
            out[:,:k]=candidate.gather(1,values.argsort(1,descending=True))
            ap,pr=score(out);key=f'{name}-{k}';records[key]=summary(ap,pr,base[0])
            evidence[key+'_ap']=ap;evidence[key+'_p']=pr
    torch.save(evidence,O/f'{split}-candidate.pt')
    report={'split':split,'baseline':summary(*base),'controls':records,'seconds':time.time()-start,'diagnostic_only':True}
    (O/f'{split}-candidate.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
