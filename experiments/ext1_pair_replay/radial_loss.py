"""Replay exact class contributions and three alternative queries on sampled inversions."""
from .radial import io,torch,np,extract
from . import radial

def rank(s):
    o=((s.cpu()+1)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.).topk(s.shape[1],1,sorted=True).indices
    return torch.empty_like(o).scatter_(1,o,torch.arange(1,s.shape[1]+1).expand_as(o)).short().numpy()

@torch.inference_mode()
def run():
    io.setup();ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    names,g,s=io.labels();gl=g.numpy();src=s.numpy();y=gl[src];ids,ix=np.unique(src,return_inverse=True)
    bank=torch.empty((len(gl),len(scale)),device='cuda')
    for l,_,z,p in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
    r=np.empty((len(y),len(g)),dtype='i2');ph=np.empty((len(ids),len(g)),dtype='i2')
    for l,_,q,h in extract('sketch',ij,scale,'R'):r[l:l+len(q)]=rank(q@bank.T)
    for l in range(0,len(ids),32):ph[l:l+32]=rank(bank[ids[l:l+32]]@bank.T)
    del bank
    pool=[np.where(ix==j)[0] for j in range(len(ids))];qp=[np.where(y==c)[0] for c in range(25)]
    z=np.zeros((len(y),25));a=np.zeros((2,len(y),9));gen=[np.random.default_rng(k) for k in (42,43)]
    for i,c in enumerate(y):
        j=ix[i];d=pool[j];d=d[d!=i];other=qp[c];other=other[ix[other]!=j]
        rr=r[i];o=rr.argsort();pos=o[gl[o]==c];neg=o[gl[o]!=c];rp=rr[pos].astype(float);n=rp.astype(int)-np.arange(1,len(pos)+1)
        w=1/rp/len(pos);loss=n@w
        if loss==0:continue
        z[i]=np.bincount(gl[neg],np.r_[0.,w[::-1].cumsum()][len(pos)-np.searchsorted(rp,rr[neg])],minlength=25)
        for e,rng in enumerate(gen):
            k=2048;b=rng.choice(len(pos),size=k,p=w*n/loss);u=pos[b];v=neg[rng.integers(n[b])];assert (rr[v]<rr[u]).all()
            if not len(d):a[e,i,8]=loss;continue
            t=rng.choice(d,k);l=rng.choice(other,k)
            code=4*(ph[j,u]<ph[j,v])+2*(r[t,u]<r[t,v])+(r[l,u]<r[l,v])
            a[e,i,:8]=np.bincount(code,minlength=8)*loss/k
        if i%3000==0:print(i,flush=True)
    np.savez_compressed(io.OUT/'radial_loss.npz',x=z,a=a,names=names,y=y,code=io.sha(__file__),base=io.sha(radial.__file__),photo=p,sketch=h,gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
