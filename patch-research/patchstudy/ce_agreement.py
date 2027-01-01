"""Two different photos name the same concept. Test the conditioning and the self-pair control separately."""
from ce_read import *

def witness(P,idx):
    n,k=idx.shape
    W=t.zeros((n,n),device=P.device).scatter_(1,idx,1./k)
    M=W@P
    selfpair=W@P.square()
    del W,P
    distinct=M.square().add_(selfpair,alpha=-1/k).clamp_min_(0).mul_(k/(k-1))
    print('identities',n,float((M.sum(1)-1).abs().max()),float(distinct.sum(1).min()))
    assert (distinct.sum(1)>0).all()
    return M,distinct,selfpair

def condition(x):return x.div_(x.sum(1,keepdim=True).clamp_min(1e-32))

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    idx=context(G)
    M,D,S=witness(post(B,T),idx)
    Z=Q
    rows={}
    # Each retrieval rule maps each photo to one fixed vector before queries arrive.
    for name in ['mean','distinct','conditional','same','power']:
        R={'mean':lambda:M,'distinct':lambda:D,'conditional':lambda:condition(D),'same':lambda:condition(S),'power':lambda:condition(M.square())}[name]()
        rows[name]=[metric(post(Z[i:i+128],T)@R.T,L,Y[i:i+128],j).cpu() for i in range(0,len(Z),128)]
        del R
    z=np.load(f'ce_apbase{j}.npz')
    assert np.array_equal(z['y'],Y.cpu().numpy())
    mask=t.cat([(L[((f-m.mu)@m.G.T).topk(200,1).indices]==Y[i:i+len(f),None]).sum(1).cpu()<100 for i in range(0,len(F),128) for f in [F[i:i+128]]]).numpy()
    d=evaluate(j,rows,'agreement')
    ref=np.load(f'ce_apsupport{j}.npz')['mean']
    assert abs(d['mean'][:,0].mean()-ref[:,0].mean())<0.01
    out=results(d,mask)
    out['vs_mean']={k:ci(v[:,0]-d['mean'][:,0],z['y']) for k,v in d.items()}
    out['vs_power']=ci(d['conditional'][:,0]-d['power'][:,0],z['y'])
    out['sha']=digest(f'ce_apagreement{j}.npz')
    save('ce_agreement',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
