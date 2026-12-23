"""Exact conditional winner in one image at either side of the final FFN."""
from pathlib import Path
from . import role_angular as ang
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm


def joint(a,b):
    # For sorted ratios a_i/b_i, max(a_j/a_i,b_j/b_i) switches at i.
    I=(a/b).argsort(-1);x=a.gather(1,I);y=b.gather(1,I)
    u=x.flip(1).cumsum(1).flip(1)/x
    w=torch.nn.functional.pad(y[:,:-1].cumsum(1),(1,0))/y
    return torch.empty_like(x).scatter_(1,I,1/(u+w))

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];_,paths=io.paths()
    x=c['q'].cuda();g=ang.extract(ck,paths,c['g'])[1:]
    assert len(x)==14179 and len(paths)==17100
    tags=['z','survive','mid'];sums=[];errors=[];res=[];all_scores=[]
    for key in tags:
        Q=rm.embed(x,T[0],mu,False)
        if key in ('z','pre'):
            G=rm.embed(g[int(key=='z')],T[1],mu,False)
        else:
            G=x.new_empty(len(paths),len(mu))
            for i in range(0,len(G),128):
                sl=slice(i,i+128);a,b=(100*(g[:,sl]@T[1].T)+mu.log()).double().softmax(-1)
                h=joint(a,b) if key=='survive' else (a*b).sqrt()
                if key=='survive':
                    assert (h<=torch.minimum(a,b)+1e-10).all()
                    res.extend(h.sum(1).tolist())
                G[sl]=(h/h.sum(1,keepdim=True))*(mu.min()/mu).sqrt()
        all_scores.append(torch.cat([(b@G.T).cpu() for b in Q.split(64)]));del Q,G
    g=torch.from_numpy(r['g']).long();src=torch.from_numpy(r['s']).long();y=g[src]
    has=torch.bincount(src,minlength=len(g))>0;rows=[];den=torch.arange(1,len(g)+1,dtype=torch.double);idx=torch.arange(len(g))
    for l in range(0,len(x),64):
        sl=slice(l,l+64);pos=y[sl,None]==g;rec=[]
        for j in [0,2]:
            for m,n in [(j,j),(1,j),(j,1),(1,1)]:
                scores=torch.where(pos,all_scores[m][sl],all_scores[n][sl]);T=((scores+1)*.5).clamp(torch.finfo(scores.dtype).eps,1)
                order=T.topk(len(g),1,sorted=True).indices;ok=g[order]==y[sl,None]
                ap=((ok.cumsum(1)/den*ok).sum(1)/ok.sum(1));rk=torch.empty_like(order).scatter_(1,order,idx.expand_as(order))
                win=((rk>rk.gather(1,src[sl,None]))&has&pos).sum(1)/99
                rec.append(torch.stack([ap,win],1))
        rows.append(torch.stack(rec))
    out=torch.cat(rows,1);w=1/torch.bincount(src)[src].double();out[:,:,1]*=w
    vals=torch.stack([out[:,y==k].sum(1) for k in range(25)],1)
    np.savez_compressed(io.OUT/'role_survloss.npz',a=vals.numpy(),code=io.sha(__file__),gpu=torch.cuda.get_device_name(),ref=io.sha(io.OUT/'role_survival.npz'))
if __name__=='__main__':run()
