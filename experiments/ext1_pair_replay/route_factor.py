"""Is a factorial interaction between paths already present before rank and AP? Diagnostics only."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,ordered_spatial as os,route_symmetric as rs

def contrast(x):
    return (x[0]-x[1])+(x[3]-x[2])
def interaction(x):
    d=contrast(x)/4
    return torch.stack([d,-d,-d,d])
def remove(x):
    return x-interaction(x)

def embed(v,t,mu):
    z=torch.empty((len(v),len(mu)),device=v.device)
    A=v.new_empty(len(v),dtype=torch.double)
    log=mu.log();scale=(mu.min()/mu).sqrt()
    for l in range(0,len(v),512):
        sl=slice(l,l+512);x=100*(v[sl]@t.T)+log
        A[sl]=x.double().logsumexp(1)
        z[sl]=x.softmax(1)*scale
    return z,A

def ap(u,t):
    r=torch.arange(1,u.size(2)+1,device=u.device,dtype=torch.double)
    order=u.argsort(dim=2,descending=True,stable=True)
    h=t.unsqueeze(0).expand_as(u).gather(2,order)
    return (h.cumsum(2)*h/r).sum(2)/h.sum(2)

def audit(V,T,mu,g,s,role,linear):
    length=len(s)
    mat=V['q'].new_empty((4,length,len(g)))
    marginal=[]
    cache={}
    def code(k,i):
        if role in ('q','g') and role!=k:
            if k not in cache:
                cache[k]=embed(V[k][0],T[int(k=='g')],mu)
            return cache[k]
        return embed(V[k][i],T[int(k=='g')],mu)
    for i in range(4):
        Q,A=code('q',i);G,B=code('g',i)
        marginal.append(-B)
        for j in range(0,len(Q),64):
            mat[i,j:j+64]=Q[j:j+64]@G.T
        del Q,G,A,B
    del cache
    assert mat.min()>0
    h=interaction(torch.stack(marginal))[:,None,:]
    if role=='q':assert h.abs().max()==0
    results=[];err=0.
    for j in range(0,length,64):
        sl=slice(j,j+64)
        t=g[s[sl],None]==g
        x=mat[:,sl].double().log()
        C=remove(x)
        err=max(err,float(abs(contrast(C)).max()))
        # x minus the marginal interaction, minus the joint interaction, minus both.
        cols=[x,x-h,C+h,C] if linear else [x,C]
        results.append(torch.stack([ap(u,t) for u in cols],1).permute(2,1,0))
    values=torch.cat(results).cpu().numpy()
    y=g[s].cpu().numpy()
    return np.stack([os.aggregate(v,y) for v in values.transpose(1,0,2)]),err

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    meta=io.OUT/'route_symmetric.npz';prior=np.load(meta)
    assert prior['code']==io.sha(rs.__file__)
    V={};errors=[]
    for k in ('q','g'):
        loc=io.META/('symmetric_'+k+'.pt');assert prior[k+'file']==io.sha(loc)
        a=torch.load(loc,map_location='cpu',mmap=True,weights_only=True)
        V[k]=torch.stack([c[k].contiguous()]+[a[:,i] for i in (1,2,3)]).cuda()
    out={}
    for linear in [False,True]:
        if linear:
            V={k:remove(x.double()).float() for k,x in V.items()}
            for k,x in V.items():errors.append(float(abs(contrast(x.double())).max()))
        g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
        for role in ('both','q','g'):
            u,e=audit(V,T,mu,g,s,role,linear)
            print(role,linear,100*u.sum(1)/len(s),'err',e,flush=True)
            out[role+str(int(linear))]=u;errors.append(e)
    assert max(errors)<1.e-6
    np.savez_compressed(io.OUT/'route_factor.npz',**out,code=io.sha(__file__),
        os=io.sha(os.__file__),rm=io.sha(rm.__file__),sym=io.sha(meta),err=errors,
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
