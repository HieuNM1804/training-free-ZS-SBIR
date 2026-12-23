from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,role_constrain as rc

def account(v,orders,h):
    m=h.sum();j=np.arange(1,m+1);rank=[];count=[];aps=[]
    for o in orders:
        u=h[o];r=np.flatnonzero(u)+1;rank.append(r);aps.append((j/r).mean())
        n=np.empty(len(o),int);n[o]=u.cumsum();count.append(n[~h])
    z,k,f=v;pos=np.sort(-z[h]);upper=[]
    for a in [z,np.minimum(k,z),np.minimum(f,z)]:
        before=np.searchsorted(np.sort(-a[~h]),pos,side='left')
        upper.append((j/(j+before)).mean())
    u,w=count;R,T=rank;c=np.r_[0.,(j/(m*R*T)).cumsum()];delta=c[w]-c[u]
    quart=np.bincount((j-1)*4//m,j/m*(1/T-1/R),minlength=4)
    return aps,upper,quart,delta,u,m

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    q=c['q'].cuda();g=c['g'].cuda();P=rm.embed(q,T[0],mu,True);L=rm.embed(g,T[1],mu,True)/mu
    K=[];A=[]
    for x in P.split(128):
        K.append((rc.constrained(x,L,mu)*mu.min()).cpu());A.append((((x*(x>mu))@L.T)*mu.min()).cpu())
    del P,L
    Q=rm.embed(q,T[0],mu,False);G=rm.embed(g,T[1],mu,False)
    Z=torch.cat([(x@G.T).cpu() for x in Q.split(64)]);K=torch.cat(K);F=torch.cat(A)
    g=r['g'];y=g[r['s']];rows=[]
    for l in range(0,len(q),64):
        sl=slice(l,l+64);v=[(x[sl]+1)*.5 for x in [Z,K,F]]
        orders=[x.topk(len(g),1,sorted=True).indices.numpy() for x in v[:2]]
        cost=Z[sl].double().log()-K[sl].double().log()
        for i,o in enumerate(zip(*orders)):
            h=g==y[l+i];a,b,t,d,u,m=account([x[i].numpy() for x in v],o,h)
            x=cost[i].numpy();p=x[h].mean();z=x[~h];ix=np.where(u==0,0,np.where(u==m,2,1))
            B=lambda val:np.bincount(ix,val,minlength=3)
            rows.append(np.r_[1,a,b,t,p,B(None),B(z),B(z-p)/len(z),B(d.clip(min=0)),B((-d).clip(min=0))])
    z=np.array(rows);assert np.max(abs(z[:,2]-z[:,1]-z[:,6:10].sum(1)))<1e-10
    out=np.zeros((25,z.shape[1]));np.add.at(out,y,z)
    np.savez_compressed(io.OUT/'role_rankbound.npz',a=out,code=io.sha(__file__),rc=io.sha(rc.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
