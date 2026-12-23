"""Last-block sublayer interventions and the two-source agreement error."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,route_symmetric as rs

def measure(Q,G,r):
    g=torch.as_tensor(r['g'],device='cuda',dtype=torch.long)
    s=torch.as_tensor(r['s'],device='cuda',dtype=torch.long)
    ids=s.unique();y=g[s];rows=[]
    for j in range(25):
        ix=y==j;src=ids[g[ids]==j];assert len(src)==100
        loc=torch.searchsorted(src,s[ix]);n=loc.bincount().double()
        K=Q[ix].double()@G[src].double().T
        votes=.5+.5*(K.gather(1,loc[:,None])-K).sign()
        prob=K.new_zeros(100,100).index_add_(0,loc,votes)/n[:,None]
        i,h=torch.triu_indices(100,100,1,device='cuda');a=prob[i,h];b=prob[h,i]
        rows.append(torch.stack([a*b,a*(1-b)+b*(1-a),(1-a)*(1-b),.5*(a+b)]).mean(1))
    return torch.stack(rows).cpu().numpy()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    meta=io.OUT/'route_symmetric.npz';f=np.load(meta);assert f['code']==io.sha(rs.__file__)
    V={};out=[]
    for k in ('q','g'):
        path=io.META/('symmetric_'+k+'.pt');assert f[k+'file']==io.sha(path)
        a=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
        assert (a[:,0]-c[k]).abs().max()<1e-6
        V[k]=[c[k].cuda()]+[a[:,j].contiguous().cuda() for j in range(1,4)]
    for z in [False,True]:
        def get(k,i,j):return rm.embed(V[k][i],T[j],mu,False) if z else V[k][i]
        Q0=get('q',0,0);G0=get('g',0,1);by=[]
        for i in range(4):
            Q=get('q',i,0);G=get('g',i,1)
            by.append(np.stack([measure(Q,G0,r),measure(Q0,G,r)]));del Q,G
        out.append(np.stack(by));print(z,out[-1].mean(2),flush=True)
    np.savez_compressed(io.OUT/'role_splitpath.npz',x=np.stack(out),code=io.sha(__file__),rm=io.sha(rm.__file__),nt=io.sha(nt.__file__),ref=io.sha(meta),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
