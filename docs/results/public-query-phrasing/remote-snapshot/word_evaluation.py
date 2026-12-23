"""Full query evaluation with shared ranking for identical inferred public words."""
import torch
@torch.inference_mode()
def evaluate_words(pred,table,ql,gl,split,canonical):
    cut=200 if split=='sketchy_2' else len(gl);pk=200 if split=='sketchy_2' else 100
    used,inverse=pred.unique(sorted=True,return_inverse=True)
    rankings=table[:,used].T.argsort(1,descending=True)[:,:cut].cpu()
    labels=gl[rankings];classes=ql.unique();aps=torch.empty((len(used),len(classes)));ps=torch.empty_like(aps)
    for i,c in enumerate(classes):
        hit=(labels==c).float()
        aps[:,i]=(hit.cumsum(1)/torch.arange(1,cut+1)*hit).sum(1)/hit.sum(1).clamp_min(1)
        ps[:,i]=hit[:,:pk].mean(1)
    cls=torch.searchsorted(classes,ql);ap=aps[inverse.cpu(),cls];pr=ps[inverse.cpu(),cls]
    levels=torch.linspace(.75,-.75,cut);ordered=torch.stack((levels,(1-levels.square()).sqrt()),1);err=0.
    for i in range(len(used)):
        row=int((inverse==i).nonzero()[0]);ca,cp,_,_=canonical(torch.tensor([[1.,0.]]),ordered,ql[row:row+1],gl[rankings[i]],split)
        err=max(err,abs(float(ca)-float(ap[row])),abs(float(cp)-float(pr[row])))
    assert len(ap)==len(ql) and err<2e-6
    return ap,pr,{'canonical_max_error':err,'canonical_queries':len(used),'all_queries_evaluated':len(ap)}
