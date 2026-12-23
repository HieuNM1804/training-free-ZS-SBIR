"""Per-photo accounting of AP changes using only final permutations."""
from . import radial
from .radial import io,torch,np,extract,metric,freeze

@torch.inference_mode()
def run():
    io.setup();_,gl,s=io.labels();y=gl[s];N=len(y);n=len(gl);g=gl.numpy()
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=torch.empty((n,len(scale)),device='cuda')
    for l,_,z,photo in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
    G=freeze.source('photo')[0]['visual'].cuda();Q=freeze.source('sketch')[0]['visual']
    x=np.zeros((25,n,4));ap=np.zeros((N,2));bins=np.zeros((N,4,2));arr=np.arange(n)
    for l,_,q,sketch in extract('sketch',ij,scale,'R'):
        t=slice(l,l+len(q));orders=[]
        for j,z in enumerate([Q[t].cuda()@G.T,q@bank.T]):
            orders.append(((z.cpu()+1.)*.5).clamp(min=torch.finfo(z.dtype).eps,max=1.).topk(n,1,sorted=True).indices.numpy())
        for i,(a,b) in enumerate(zip(*orders),l):
            c=int(y[i]);ok=(g==c);m=ok.sum();j=np.arange(1,m+1,dtype=float);rank=[];num=[]
            for h,o in enumerate([a,b]):
                hit=ok[o];r=arr[hit]+1;rank.append(r);ap[i,h]=np.mean(j/r);t=np.empty(n,int);t[o]=hit.cumsum();num.append(t)
                x[c,~ok,2+h]+=1-t[~ok]/m
            f,r=rank;w=j/(m*f*r);pre=np.r_[0.,w.cumsum()];d=pre[num[1]]-pre[num[0]];d[ok]=0
            x[c,:,0]+=np.maximum(d,0);x[c,:,1]+=np.maximum(-d,0)
            assert abs(d.sum()-np.diff(ap[i])[0])<1e-10
            for h,t in enumerate([f-r,r-f]):bins[i,:,h]=np.bincount(((j-1)*4//m).astype(int),w*np.maximum(t,0),minlength=4)
        if l%4096==0:print(l,flush=True)
    np.savez_compressed(io.OUT/'radial_crossing.npz',x=x,ap=ap,bins=bins,y=y.numpy(),g=g,sketch=sketch,photo=photo,gpu=torch.cuda.get_device_name(),code=io.sha(__file__),base=io.sha(radial.__file__),evaluator=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
