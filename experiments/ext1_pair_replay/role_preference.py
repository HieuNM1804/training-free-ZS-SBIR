"""Compare two independently chosen sketches per source pair. No score changes."""
from .radial import io,torch,np,freeze,metric,extract
from . import native_ties as nt,refine_measure as rm,paired_rivals as pv

def assess(scores,r):
    g=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long();y=g[s]
    ids,rev,n=s.unique(return_inverse=True,return_counts=True)
    assert len(ids)==2500 and torch.bincount(g[ids]).eq(100).all()
    A=[];scores0=[];j=0
    for S in scores:
        S=S.cpu();sl=slice(j,j+len(S));j+=len(S)
        A.append(metric.evaluate.batched_metrics(S,y[sl],g,0,100))
        scores0.append((1+S[:,ids])*.5)
    assert j==len(s);scores=torch.cat(scores0).cuda();rows=[]
    i,h=torch.triu_indices(100,100,1,device='cuda');idx=torch.arange(len(i),device='cuda')
    weights=(1/n[rev].double()).cuda();slab=g[ids];Y=y.cuda()
    for k in range(25):
        loc=(slab==k).nonzero().flatten();assert len(loc)==100
        ix=loc.cuda();ref=scores[:,ix];own=Y==k;ot=~own
        u=torch.searchsorted(loc,rev[y==k].contiguous()).cuda()
        P=torch.zeros(100,len(i),device='cuda',dtype=torch.double);O=[]
        for t in range(0,len(i),256):
            a=slice(t,t+256);f=.5+.5*(ref[:,i[a]]-ref[:,h[a]]).sign()
            P[:,a].index_add_(0,u,f[own].double()*weights[own,None])
            O.append((weights[ot]@f[ot].double())/2400)
        left=P[i,idx];right=P[h,idx];same=(P.sum(0)-left-right)/98;other=torch.cat(O)
        a=left*(1-right);b=left*right;c=(1-left)*(1-right);d=(1-left)*right
        assert (a+b+c+d-1).abs().max()<1e-10
        v=torch.stack([a,b+c,d,b*same+c*(1-same),b*other+c*(1-other),.5*(left+1-right)])
        rows.append(v.mean(1).cpu().numpy())
    print(np.mean(rows,0),torch.cat(A).double().mean(0),flush=True)
    return np.stack(rows),torch.cat(A).double().mean(0).numpy()

def radial_scores():
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=torch.empty((17100,len(scale)),dtype=torch.float32,device='cuda')
    for l,_,z,_ in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
    assert l+len(z)==len(bank)
    for l,_,v,_ in extract('sketch',ij,scale,'R'):yield v@bank.T

def scores(tag,c,T,mu):
    if tag=='R':
        yield from radial_scores();return
    if tag=='fixed':
        Q,G=(freeze.source(k)[0]['visual'].cuda() for k in ['sketch','photo'])
    else:
        Q=c['q'].cuda();G=c['g'].cuda()
        if tag=='B1':Q=pv.query(pv.rebuild(*c['W'].cuda()),Q,601,30.)
        elif tag=='W0':Q,G=((100*(v@t[:601].T)).softmax(1) for v,t in zip((Q,G),T))
        elif tag in ['h','z']:
            Q,G=(rm.embed(v,t,mu,False) for v,t in zip((Q,G),T))
            if tag=='h':Q,G=Q/Q.sum(1,keepdim=True),G/G.sum(1,keepdim=True)
        else:assert tag=='CLS'
    for x in Q.split(64):yield x@G.T

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c);rows=[];ap=[]
    names=['CLS','fixed','R','B1','W0','h','z']
    for tag in names:
        print(tag,flush=True);a,b=assess(scores(tag,c,T,mu),r);rows.append(a);ap.append(b)
    np.savez_compressed(io.OUT/'role_preference.npz',x=np.stack(rows),ap=np.stack(ap),names=names,code=io.sha(__file__),rm=io.sha(rm.__file__),pv=io.sha(pv.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
