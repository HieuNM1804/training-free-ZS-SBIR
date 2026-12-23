"""Account for gains and harms by the number of positive crossings per negative."""
from .radial import io,torch,np
from . import native_ties as nt,role_tangent as rt,refine_measure as rm

def account(g,y,orders):
    n=len(g);hit=g==y;m=hit.sum();j=np.arange(1,m+1,dtype=float)
    ap=[];count=[];ranks=[];ans=[]
    for o in orders:
        p=hit[o];r=np.flatnonzero(p)+1;ranks.append(r);ap.append(np.mean(j/r))
        k=np.empty(n,int);k[o]=np.cumsum(p);count.append(k[~hit])
    for a,b in zip(count[1:],ranks[1:]):
        w=np.r_[0.,(j/(m*ranks[0]*b)).cumsum()]
        v=w[count[0]]-w[a];u=np.abs(count[0]-a)
        ix=np.where(u<=1,0,np.where(u*4<=m,1,np.where(u*2<=m,2,3)))
        ans.append([np.bincount(ix,weights=z.clip(min=0),minlength=4) for z in (v,-v)])
    return ap,ans

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    path=io.META/'redraw_contrast_q.pt';assert io.sha(path)==np.load(io.OUT/'redraw_contrast.npz')['features']
    H=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    q=c['q'].cuda();g=c['g'].cuda();Q=rm.embed(q,T[0],mu,False);G=rm.embed(g,T[1],mu,False)
    y=r['g'][r['s']];n=len(g);ap=[];data=[]
    for i in range(0,len(q),64):
        a=slice(i,i+64);X=rt.vectors(q[a],H['R'][a,0].cuda());orders=[]
        for S in (X[:,2].contiguous()@g.T,X[:,1].contiguous()@g.T,Q[a]@G.T):
            orders.append(((S.cpu()+1.)*.5).clamp(min=torch.finfo(S.dtype).eps,max=1.).topk(n,1,sorted=True).indices.numpy())
        for l,o in enumerate(zip(*orders),i):
            u,v=account(r['g'],y[l],o);ap.append(u);data.append(v)
        if i%4096==0:print(i,flush=True)
    ap=np.asarray(ap);data=np.asarray(data);print(ap.mean(0),data.mean(0))
    np.testing.assert_allclose(ap[:,:1]-ap[:,1:],(data[:,:,0]-data[:,:,1]).sum(2),atol=1e-10,rtol=0)
    np.savez_compressed(io.OUT/'role_crosscost.npz',x=data,ap=ap,y=y,code=io.sha(__file__),rt=io.sha(rt.__file__),rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
