"""Class and source ranking. Keep every gallery row."""
from . import radial
from .radial import io,torch,np,extract

def measure(r,idx,own,n):
    m=len(r);t=r-np.arange(1,m+1);w=1./(m*r)
    a=(t*w)[::-1].cumsum()[::-1];b=w[::-1].cumsum()[::-1]
    v=np.stack([a[0]-a+t*w,t*(b-w),a-t*b],1)
    assert abs(v.sum(1)-a[0]).max()<1.e-10 and v.min()>-1.e-10
    special=np.flatnonzero(idx);assert len(special)==100
    return np.r_[r[own],(special>own).sum()/99,1-own/(m-1),1-t[own]/(n-m),1-(t.sum()-t[own])/((m-1)*(n-m)),1-a[0],v[own],v[idx].mean(0)]

@torch.inference_mode()
def run():
    io.setup();_,gl,src=io.labels();g=gl.numpy();s=src.numpy();y=g[s];n=len(g)
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=torch.empty((n,len(scale)),device='cuda');out=[];ids=np.bincount(s,minlength=n)>0
    for l,_,z,ph in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
    for l,_,q,sk in extract('sketch',ij,scale,'R'):
        score=((q@bank.T).cpu()+1)*.5
        order=score.clamp(min=torch.finfo(score.dtype).eps,max=1.).topk(n,1,sorted=True).indices.numpy()
        for i,z in enumerate(order,l):
            r=np.flatnonzero(g[z]==y[i]);p=z[r];k=np.flatnonzero(p==s[i]).item()
            out.append(measure(r+1,ids[p],k,n))
        if l%4096==0:print(l,flush=True)
    np.savez_compressed(io.OUT/'source_order.npz',x=np.stack(out),g=g,s=s,photo=ph,sketch=sk,code=io.sha(__file__),base=io.sha(radial.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
