"""Matched 2x2 domain and double differences on four distinct sources."""
from .radial import io,torch,np,extract,freeze
from . import radial

def trial(M,y,t,r,seed):
    rng=np.random.default_rng(seed);N=len(y);bank=np.stack([np.where(t==c)[0] for c in range(25)])
    groups=[np.where(r==h)[0] for h in range(len(t))];n=np.array(list(map(len,groups)));data=np.concatenate(groups);off=n.cumsum()-n
    def draw(idx):return data[off[idx]+(rng.random(idx.shape)*n[idx]).astype(int)]
    A=np.empty((N,2,2,2,2),dtype='f')
    for start in range(0,N,64):
        sl=slice(start,start+64);i=np.arange(N)[sl,None];s=(len(i),2048);a=y[i];b=(a+rng.integers(1,25,s))%25
        k=bank[a,(r[i]%100+rng.integers(1,100,s))%100];u=rng.integers(100,size=s);j=bank[b,u];l=bank[b,(u+rng.integers(1,100,s))%100]
        assert (k!=r[i]).all() and (l!=j).all() and (t[k]==a).all() and (t[j]==b).all()
        for h,(I,J) in enumerate([(i,draw(j)),(N+r[i],N+j)]):
            if h==0:K=draw(k);L=draw(l)
            for g,(U,V) in enumerate([(K,L),(N+k,N+l)]):
                d=M[I,U]-M[I,V];q=d-(M[J,U]-M[J,V]);
                for m,v in enumerate([d,q]):A[sl,h,g,m]=np.stack([.5+.5*np.sign(v).mean(1),v.mean(1)],1)
    return A

@torch.inference_mode()
def run():
    io.setup();_,gl,src=io.labels();ids,r=np.unique(src.numpy(),return_inverse=True);t=gl.numpy()[ids];y=t[r];assert np.array_equal(t,np.arange(25).repeat(100))
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt();N=len(y)+len(t)
    R=torch.empty((N,len(scale)),device='cuda');F=torch.empty((N,512),device='cuda')
    for role in ['sketch','photo']:
        f,meta=freeze.source(role);j=0
        for l,_,z,sha in extract(role,ij,scale,'R'):
            m=np.arange(len(z)) if role=='sketch' else np.where((ids>=l)&(ids<l+len(z)))[0];b=m+l if role=='sketch' else m+len(y);c=m if role=='sketch' else ids[m]-l
            R[b]=z[c];F[b]=f['visual'][l+c].cuda();j+=len(m)
        assert j==(len(y) if role=='sketch' else len(t))
    A=[]
    for z in (F,R):
        M=(z@z.T).cpu().numpy();assert np.max(abs(M.diagonal()-1))<1e-4
        A.append([trial(M,y,t,r,i) for i in (42,43)]);print(np.mean(A[-1],axis=(0,1)),flush=True)
    np.savez_compressed(io.OUT/'radial_quad.npz',a=A,y=y,s=src.numpy(),code=io.sha(__file__),base=io.sha(radial.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
