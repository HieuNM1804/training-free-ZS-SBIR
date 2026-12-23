"""Label-assisted diagnosis only; these pairs are not a retrieval algorithm."""
import torch
from torch.nn.functional import normalize

def diagnose(q,p,ql,pl,semantic):
    ranks=semantic.argsort(1,descending=True).cpu()
    correct=pl[ranks]==ql[:,None]
    yes=correct.int().argmax(1);no=(~correct).int().argmax(1)
    ids=torch.arange(len(q));good=ranks[ids,yes];bad=ranks[ids,no]
    wrong=(yes>no);in200=yes<200
    qi=q[:,0];pi=p[:,0]
    dq=q[:,1:]-qi[:,None];dp=p[:,1:]-pi[:,None]
    # Orthogonal components control the image-dependent scalar response.
    tangent=lambda d,x:d-(d*x[:,None]).sum(-1,keepdim=True)*x[:,None]
    descriptor={'raw':(dq,dp),'tangent':(tangent(dq,qi),tangent(dp,pi)),
                'native':(qi[:,None],pi[:,None]),
                'mean_response':(dq.mean(1,keepdim=True),dp.mean(1,keepdim=True)),
                'centered_response':(dq-dq.mean(1,keepdim=True),dp-dp.mean(1,keepdim=True))}
    rows={};report={'pairs':len(q),'baseline_wrong':int(wrong.sum()),'wrong_correct_in200':int((wrong&in200).sum())}
    for name,(a,b) in descriptor.items():
        shuffled=normalize(b.roll(1,1).flatten(1),dim=1)
        a=normalize(a.flatten(1),dim=1);b=normalize(b.flatten(1),dim=1)
        margin=(a*(b[good]-b[bad])).sum(1).cpu()
        null=(a*(shuffled[good]-shuffled[bad])).sum(1).cpu()
        rows[name]=margin;rows[name+'_permuted']=null
        report[name]={}
        for subset,mask in [('all',torch.ones(len(q),dtype=torch.bool)),('wrong',wrong),('wrong_in200',wrong&in200)]:
            z=margin[mask];n=null[mask]
            report[name][subset]={'n':len(z),'correct_preference':(z>0).float().mean().item(),'permuted_preference':(n>0).float().mean().item(),'mean_margin':z.mean().item()}
    rows.update(good=good,bad=bad,wrong=wrong,correct_rank=yes)
    return report,rows
