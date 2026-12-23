"""Reference effects measured only after ranking. No query bank is used for inference."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,ordered_spatial as os,route_mediated_ap as rk

def reference(x,s,g,log):
    # Each of the classes gives equal weight to every other source in that class.
    ids,j=s.unique(return_inverse=True)
    c=g[ids]
    assert len(ids)==2500 and (c.bincount()==100).all()
    m=torch.zeros((2500,x.size(1)),device=x.device,dtype=torch.double)
    for l in range(0,len(j),256):
        sl=slice(l,l+256);u=j[sl]
        t=x[sl].double()
        if log:t=t.log()
        m.index_add_(0,u,t/j.bincount()[u,None])
    h=torch.stack([m[c==k].mean(0) for k in range(25)])
    z=(h.sum(0)+((h[c]-m)/99))/25
    # Independent construction for three sources without a leave-one-out shortcut.
    for l in [0,513,2499]:
        w=torch.ones_like(c,dtype=torch.double)/100
        w[c==c[l]]=1/99;w[l]=0
        torch.testing.assert_close(w@m/25,z[l],rtol=1.e-10,atol=1.e-12)
    return z,j

def ap(v,t):
    idx=v.argsort(dim=1,descending=True,stable=True)
    y=t.gather(1,idx)
    ranks=torch.arange(1,v.size(1)+1,device=v.device,dtype=torch.double)
    return (y.cumsum(1)*y/ranks).sum(1)/y.sum(1)

def analyze(rows,S,g,s,k,ref):
    y=g[s];results=[];mat={}
    for i,x in enumerate(rows):
        assert x.isfinite().all()
        B,j=reference(x,s,g,k=='log')
        mat[i]=(x,B)
    mx=np.zeros(2)
    for i,jj in [(0,1),(1,3),(0,3),(0,2)]:
        A,U=mat[i];H,V=mat[jj]
        ds=[]
        for l in range(0,len(y),192):
            sl=slice(l,l+192);a=A[sl].double();b=H[sl].double()
            if k=='log':a=a.log();b=b.log()
            u=V[j[sl]]-U[j[sl]];delta=b-a
            v=delta-u
            ok=g[None,:]==y[sl,None]
            ap0=ap(a,ok);ap1=ap(b,ok)
            for ix,q in [(i,ap0),(jj,ap1)]:
                lo,hi=ref[ix,sl,2:].T
                mx[0]=max(mx[0],float((lo-q).max()),float((q-hi).max()))
                mx[1]=max(mx[1],float(abs(q-ref[ix,sl,0]).max()))
            du,dv,dd=[z-z.mean(1,keepdim=True) for z in (u,v,delta)]
            ds.append(torch.stack([ap0,ap(a+u,ok),ap(b-u,ok),ap1,
                du.square().mean(1),dv.square().mean(1),(du*dv).mean(1),dd.square().mean(1)],1))
        x=torch.cat(ds).cpu().numpy()
        results.append(os.aggregate(x,y.cpu().numpy()))
        print(k,i,jj,x.mean(0),mx,flush=True)
    assert mx[0]<1.e-6
    S[k]=np.stack(results);S[k+'err']=mx

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    meta=io.OUT/'route_symmetric.npz';prior=np.load(meta)
    path=io.OUT/'route_mediated_ap.npz';rank=np.load(path)
    assert rank['code']==io.sha(rk.__file__) and rank['sym']==io.sha(meta)
    V={}
    for k in ('q','g'):
        loc=io.META/('symmetric_'+k+'.pt');assert prior[k+'file']==io.sha(loc)
        a=torch.load(loc,map_location='cpu',mmap=True,weights_only=True)
        V[k]=[c[k].contiguous().cuda()]+[a[:,i].contiguous().cuda() for i in (1,2,3)]
    out={}
    for kind in ['v','z']:
        rows=[]
        for i in range(4):
            Q=V['q'][i];G=V['g'][i]
            if kind=='z':
                Q=rm.embed(Q,T[0],mu,False);G=rm.embed(G,T[1],mu,False)
            X=torch.empty((len(Q),len(G)),device=Q.device)
            for a in range(0,len(Q),64):X[a:a+64]=Q[a:a+64]@G.T
            rows.append(X);del Q,G,X
        loc=io.OUT/('route_mediated_ap_'+kind+'both.npz')
        assert io.sha(loc)==rank[kind+'bothfile']
        ref=torch.from_numpy(np.load(loc)['x']).cuda()
        g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
        if kind=='z':assert all(x.min()>0 for x in rows)
        analyze(rows,out,g,s,kind,ref)
        if kind=='z':analyze(rows,out,g,s,'log',ref)
        del rows
    np.savez_compressed(io.OUT/'route_offset.npz',**out,code=io.sha(__file__),
        os=io.sha(os.__file__),rm=io.sha(rm.__file__),rank=io.sha(path),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
