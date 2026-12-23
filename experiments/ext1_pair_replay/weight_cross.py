"""Post hoc order statistics of the two fixed endpoints."""
from . import weight_null as wn,radial
from .radial import io,torch,np,extract

@torch.inference_mode()
def run():
    io.setup();_,gl,src=io.labels();y=gl[src].numpy();g=gl.numpy();n=len(g)
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    u=wn.radial_axis.references(ij,scale)[0];bank=torch.empty((n,len(scale)),device='cuda')
    for l,_,z,photo in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
    orig=np.empty((len(y),n),dtype='i2');x=np.zeros((25,n,3));ap=np.zeros((len(y),3))
    for k in [0,1]:
        if k:
            for l in range(0,n,128):bank[l:l+128]=wn.project(bank[l:l+128],u)
        for l,_,q,sketch in extract('sketch',ij,scale,'R'):
            score=((wn.project(q,u) if k else q)@bank.T).cpu()
            o=((score+1)*.5).clamp(min=torch.finfo(score.dtype).eps,max=1.).topk(n,1,sorted=True).indices.numpy()
            if not k:orig[l:l+len(q)]=o;continue
            for i,b in enumerate(o,l):audit(i,orig[i],b,g,y,x,ap)
            if l%4096==0:print(l,flush=True)
    np.savez_compressed(io.OUT/'weight_cross.npz',x=x,ap=ap,y=y,g=g,code=io.sha(__file__),photo=photo,sketch=sketch,wn=io.sha(wn.__file__),base=io.sha(radial.__file__),gpu=torch.cuda.get_device_name())

def audit(i,a,b,g,y,x,ap):
    c=y[i];ok=(g==c);m=int(ok.sum());j=np.arange(1,m+1,dtype=float)
    ranks=[];num=[]
    for h,o in enumerate((a,b)):
        hit=ok[o];r=np.flatnonzero(hit)+1;ranks.append(r);ap[i,h]=np.mean(j/r)
        t=np.empty(len(g),dtype=np.int32);t[o]=hit.cumsum();num.append(t)
    f,r=ranks;u,v=num
    old=np.r_[0.,(1./(m*f))[::-1].cumsum()][m-u];old[ok]=0
    pre=np.r_[0.,(j/(m*f*r)).cumsum()];d=pre[v]-pre[u];d[ok]=0
    assert abs(old.sum()+ap[i,0]-1)<1e-10 and abs(d.sum()+ap[i,0]-ap[i,1])<1e-10
    x[c,:,0]+=old;x[c,:,1]+=np.maximum(d,0);x[c,:,2]+=np.maximum(-d,0)
    cnt=np.bincount(np.maximum(u[~ok],v[~ok]),minlength=m+1)
    best=j+cnt.cumsum()[:m];assert (best<=np.minimum(f,r)).all()
    ap[i,2]=np.mean(j/best)

if __name__=='__main__':run()
