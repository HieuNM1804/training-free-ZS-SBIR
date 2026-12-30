"""Diagnostic using source IDs after scoring. Separate from benchmark metrics."""
from pairmetrics import *
@t.inference_mode()
def go(split):
    m,l,p,src=metadata();q=readfeat('q_fp');g=readfeat('p_fp'); full=predict(q,g); a=[];k=200 if split=='sketchy_2' else 100
    for start in range(0,len(q),192):
        j=slice(start,start+192); y=l[j,None]; orig=src[j,None]; s=full[j].clone();r=s.gather(1,orig);truth=y==p[None]; s.scatter_(1,orig,-10)
        rank=1+(s>r).sum(1);perc=(truth*(s<r)).sum(1)/truth.sum(1); same=(truth*(s>=r)).sum(1)
        def eval_loo(x):
            x.scatter_(1,orig,-10);idx=x.argsort(dim=1,descending=True,stable=True)[:,:-1]
            hit=(p[idx]==y); z=hit[:,:(200 if k==200 else len(p)-1)].float()
            ap=(z*z.cumsum(1)/t.arange(1,z.size(1)+1,device=x.device)).sum(1)/z.sum(1).clamp_min(1)
            return ap*100,hit[:,:k].float().mean(1)*100,p[idx[:,0]],hit[:,:k].sum(1)
        aa,pp,top,n=eval_loo(s);ba,bp,pt,mn=eval_loo(g[src[j]]@g.T)
        a.append(t.stack([aa,pp,top,n,ba,bp,pt,mn,rank,perc,same],1).cpu().numpy())
    z=np.concatenate(a);np.save('loo.npy',z);log('loo',k,z[:,:2].mean(0),z[:,4:6].mean(0),len(src.unique()),z[:,9].mean(),int(((z[:,3]==0)&(z[:,5]>=50)).sum()))
if __name__=='__main__':go(sys.argv[1])
