"""Positive photo precision and wins against other classes using only final permutations."""
from . import radial
from .radial import io,torch,np,extract,metric,freeze

@torch.inference_mode()
def run():
    io.setup();_,gl,s=io.labels();y=gl[s];N=len(y);n=len(gl);g=gl.numpy()
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=torch.empty((n,len(scale)),device='cuda')
    for l,_,z,photo in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
    G=freeze.source('photo')[0]['visual'].cuda();Q=freeze.source('sketch')[0]['visual']
    a=np.zeros((2,n,2));ap=np.zeros((N,2));sizes=np.bincount(g)
    for l,_,q,sketch in extract('sketch',ij,scale,'R'):
        t=slice(l,l+len(q))
        for h,z in enumerate([Q[t].cuda()@G.T,q@bank.T]):
            orders=((z.cpu()+1.)*.5).clamp(min=torch.finfo(z.dtype).eps,max=1.).topk(n,1,sorted=True).indices.numpy()
            for i,o in enumerate(orders,l):
                c=int(y[i]);pos=np.where(g[o]==c)[0];j=np.arange(1,sizes[c]+1)
                precision=j/(pos+1);ap[i,h]=np.mean(precision)
                a[h,o[pos],0]+=1-(pos+1-j)/(n-sizes[c]);a[h,o[pos],1]+=precision
        if l%4096==0:print(l,flush=True)
    a/=np.bincount(y.numpy())[g][None,:,None]
    np.savez_compressed(io.OUT/'radial_positive.npz',a=a,ap=ap,y=y.numpy(),g=g,sketch=sketch,photo=photo,gpu=torch.cuda.get_device_name(),code=io.sha(__file__),base=io.sha(radial.__file__))
if __name__=='__main__':run()
