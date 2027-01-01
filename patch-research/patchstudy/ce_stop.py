"""Stop at one expected matching word pair among distinct neighbors."""
from ce_read import *

def prefix(G,P):
    n=len(G)
    K=P@P.T
    k=t.zeros(n,dtype=t.long,device=G.device)
    pending=t.arange(n,device=G.device)
    width=min(128,n-1)
    while len(pending):
        for b in pending.split(max(1,min(512,2**23//width**2))):
            raw=G[b]@G.T
            raw.scatter_(1,b[:,None],-2.)
            ix=raw.topk(width,1).indices
            r=K[ix[:,:,None],ix[:,None,:]].tril_(-1).sum(2).cumsum(1)
            a=(r<1.).sum(1)+1
            k[b]=a.clamp_max(n-1) if width==n-1 else t.where(a<=width,a,0)
        pending=(k==0).nonzero().flatten()
        print('width',width,'unresolved',len(pending),flush=True)
        width=min(n-1,2*width)
    return k

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    P=post(G,T)
    k=prefix(G,P)
    mu=int(k.float().mean().round())
    ix=context(G,int(k.max()))
    h=t.arange(ix.shape[1],device=G.device)
    rules={'adaptive':k,'permuted':k[t.randperm(len(k),device=k.device)],'fixed':t.full_like(k,mu)}
    rows={}
    for name,l in rules.items():
        W=t.zeros((len(G),len(G)),device=G.device)
        W.scatter_(1,ix,(h<l[:,None]).float()/l[:,None])
        M=W@P
        del W
        M.square_()
        M.div_(M.sum(1,keepdim=True))
        L,Y=target(j)
        rows[name]=[metric(post(q,T)@M.T,L,Y[i:i+128],j).cpu() for i in range(0,len(Q),128) for q in [Q[i:i+128]]]
        del M
    d=evaluate(j,rows,'stop')
    z=np.load(f'ce_apminimal{j}.npz'); assert np.array_equal(z['y'],Y.cpu().numpy())
    d['base200']=z['qg']
    out={'k':np.percentile(k.cpu().numpy(),[0,10,50,90,100]).tolist(),'mean_k':float(k.float().mean())}
    for name,v in d.items():
        out[name]=v.mean(0).tolist()
        out['vs_'+name]=ci(d['adaptive'][:,0]-v[:,0],z['y'])
    out['sha']=digest(f'ce_apstop{j}.npz')
    save('ce_stop',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
