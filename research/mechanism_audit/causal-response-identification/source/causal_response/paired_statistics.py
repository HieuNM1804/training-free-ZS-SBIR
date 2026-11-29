"""Paired uncertainty and exact candidate-reordering oracle; evaluation only."""
import sys,json
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'causal-response-identification'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,_retrieval_metrics,summary

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);gen=torch.Generator().manual_seed(9142)
    z=torch.load(O/f'{split}.pt',weights_only=True)
    r=torch.load(O/f'{split}-candidate.pt',weights_only=True)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,pl,p=load('photo',classes)
    ix=z['indices'];q=q[ix].cuda();ql=ql[ix];p=p.cuda()
    text=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    ranks=((100*q@text.T).softmax(2).mean(1)@(100*p@photo.T).softmax(1).T).argsort(1,descending=True).cpu()
    out={'split':split,'queries':len(ix),'bootstrap_replicates':5000,'comparisons':{},'oracle':{}}
    for name,reference in [('versus_semantic','baseline_ap'),('versus_native','native-200_ap')]:
        delta=100*(r['response-200_ap']-r[reference])
        samples=delta[torch.randint(len(delta),(5000,len(delta)),generator=gen)].mean(1)
        byclass=torch.stack([delta[ql==c].mean() for c in range(len(classes))])
        macro=byclass[torch.randint(len(byclass),(5000,len(byclass)),generator=gen)].mean(1)
        out['comparisons'][name]={'query_mean':delta.mean().item(),'query_ci95':samples.quantile(torch.tensor([.025,.975])).tolist(),'class_mean':byclass.mean().item(),'class_ci95':macro.quantile(torch.tensor([.025,.975])).tolist()}
    count=200 if split=='sketchy_2' else len(p)
    levels=torch.linspace(.75,-.75,count);ordered=torch.stack((levels,(1-levels.square()).sqrt()),1)
    for k in (200,1000):
        adjusted=ranks.clone();hit=(pl[ranks[:,:k]]==ql[:,None])
        permutation=torch.argsort(hit.int(),dim=1,descending=True,stable=True)
        adjusted[:,:k]=ranks[:,:k].gather(1,permutation)
        rows=[]
        for i,row in enumerate(adjusted[:,:count]):
            ap,pr,_,_=_retrieval_metrics(torch.tensor([[1.,0.]]),ordered,ql[i:i+1],pl[row],split)
            rows.append(torch.tensor([ap,pr]))
        ap,pr=torch.stack(rows).T;out['oracle'][str(k)]=summary(ap,pr,r['baseline_ap'])
    (O/f'{split}-statistics.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

if __name__=='__main__':main(sys.argv[1])
