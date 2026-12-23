"""Control whether correlated errors are introduced by projecting onto the current drawing."""
from .radial import io,torch,np
from . import native_ties as nt,role_specific as sp,role_peer as rp,refine_measure as rm

def cases(X,g,s,n,seed):
    y=g[s];N=len(s);G=len(g)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    def rand(k):return torch.rand((k,n),device='cuda',generator=gen,dtype=torch.double)
    freq=torch.bincount(s,minlength=G)
    den=torch.arange(1,G+1,device='cuda',dtype=torch.double)
    pos=torch.empty((N,n),device='cuda',dtype=torch.long)
    other=torch.empty_like(pos)
    weights=torch.zeros((N,4,n),device='cuda',dtype=torch.double)
    for k in range(25):
        for q in torch.where(y==k)[0].split(32):
            m=len(q)
            order=X[0,q].argsort(dim=1,descending=True,stable=True)
            yes=(g[order]==k);neg=(~yes).cumsum(1)
            col=order.new_zeros((m,G+1))
            col.scatter_(1,neg*(~yes),order)
            loss=(neg/den)*yes/yes.sum(1)[:,None]
            cdf=loss.cumsum(1);total=loss.sum(1)
            h=torch.searchsorted(cdf.contiguous(),cdf[:,-1:]*rand(m),right=True).clamp(max=G-1)
            p=order.gather(1,h);b=col.gather(1,1+(neg.gather(1,h)*rand(m)).long())
            rand(m);rand(m);rand(m)
            a=X[:,q[:,None],p];v=X[:,q[:,None],b]
            ok=(p!=s[q,None])&(freq[s[q,None]]>1)
            persistent=(v[:4]>a[:4]).all(0)&ok
            pair=persistent&(v[4]>=a[4])&(a[5]>v[5])&(a[6]>v[6])
            fail=persistent&(v[4]>=a[4])&(a[5]<=v[5])&(a[6]<=v[6])
            groups=torch.stack([persistent,pair,fail,ok&~persistent],1)
            pos[q]=p;other[q]=b
            weights[q]=groups.double()*(total[:,None,None]/n)
    return pos,other,weights

def vectors(R,A):
    ret=[R]
    for v in A.unbind(1):
        v=v[:,None,:];R=R-(R*v).sum(2,keepdim=True)*v
        ret.append(R)
    U=torch.stack(ret,1)
    return (U/U.norm(dim=(2,3),keepdim=True)).float()

def read(V,G):
    return 512*(V.flatten(0,2)@G).reshape(len(V),V.size(1),49,-1).square().sum(2)

def measure(H,G,g,s,sample):
    y=g[s];n=len(s);A=H['axes'].cuda();R=H['R'][:,0].contiguous().cuda().double()
    # Populate native scores once, using the same dtype as role_specific.
    self_score=torch.empty((n,3,len(g)),device='cuda')
    for i in range(0,n,32):
        sl=slice(i,i+32);self_score[sl]=read(vectors(R[sl],A[sl]),G)
    a,b,w=sample
    all_rows=[]
    for ix in s.unique():
        q=torch.where(s==ix)[0]
        if len(q)>1:
            i,j=torch.triu_indices(len(q),len(q),1,device=q.device)
            all_rows.append(torch.stack([q[i],q[j]],1))
    ij=torch.cat(all_rows)
    assert len(ij)==35852
    cnt=s.bincount()[s]-1
    out=torch.zeros((25,4,8),device='cuda',dtype=torch.double)
    agg=torch.zeros((25,4,8),device='cuda',dtype=torch.double)
    torch.testing.assert_close(w[:,cnt==0],torch.zeros_like(w[:,cnt==0]))
    # IJ and JI require only one additional projection per direction.
    ids=torch.arange(32,device='cuda')
    for l in range(0,len(ij),32):
        q0,j0=ij[l:l+32].T
        cross=read(torch.cat([vectors(R[q0],A[j0])[:,2:],vectors(R[j0],A[q0])[:,2:]],1),G)
        for q,j,u in [(q0,j0,0),(j0,q0,1)]:
            P=a[:,q];B=b[:,q]
            def compare(x,i):
                return x[i,P]-x[i,B]
            x=torch.stack([compare(self_score[:,k],z[:,None]) for k in range(3) for z in [q,j]]+
                          [compare(cross[:,k],ids[:len(q),None]) for k in [u,1-u]],3)
            win=.5+.5*x.sign()
            mass=w[:,q]/(cnt[q][None,:,None,None]*len(a))
            out.index_add_(0,y[q],(mass@win.double()).sum(0))
            agg.index_add_(0,y[q],(mass@x.double()).sum(0))
        if l%8192==0:print(l,out.sum().item(),flush=True)
    return out.cpu().numpy(),agg.cpu().numpy()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached();T,mu=rm.bank(c)
    data=io.OUT/'role_specific.npz';prior=np.load(data)
    axes=io.OUT/'redraw_contrast.npz';raw=np.load(axes)
    assert prior['code']==io.sha(sp.__file__) and prior['axes']==io.sha(axes)
    meta=np.load(io.OUT/'role_peer.npz');assert meta['code']==io.sha(rp.__file__)
    X=rp.table(c,T,mu,r)
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    sets=[cases(X,g,s,int(meta['n']),int(seed)) for seed in meta['seeds']]
    del X
    torch.cuda.empty_cache()
    samples=[torch.stack(v) for v in zip(*sets)]
    del sets
    cnt=torch.zeros((25,4),device='cuda',dtype=torch.double).index_add_(0,g[s],samples[2].mean(0).sum(2))
    np.testing.assert_allclose(cnt.cpu().numpy(),prior['x'].mean(0)[:,:,0],atol=1e-8,rtol=0)
    path=io.META/'redraw_contrast_q.pt';assert io.sha(path)==raw['features']
    H=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    x,h=measure(H,c['g'].cuda().T.contiguous(),g,s,samples)
    print('weighted wins',x.sum(0)/cnt.cpu().numpy().sum(0)[:,None],flush=True)
    np.savez_compressed(io.OUT/'role_crossed.npz',x=x,margin=h,mass=cnt.cpu().numpy(),
        code=io.sha(__file__),nt=io.sha(nt.__file__),prior=io.sha(data),axes=io.sha(axes),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
