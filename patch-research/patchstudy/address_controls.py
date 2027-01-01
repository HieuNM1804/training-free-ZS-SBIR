"""Same-feature hashing and vector quantization under an explicit query budget."""
from prefix_regret import solve,fp_rows
from tied_address import addr,compress,report,paths,np,t,init,save,load_words,measure
import torch.nn.functional as fn
import time


def nearest(M,C):
    return (M@C.T-.5*C.square().sum(1)).argmax(1)


def lloyd(M,seed):
    n,d=M.shape
    g=t.Generator(device=M.device).manual_seed(seed)
    h=t.randint(n,(1,),device=M.device,generator=g)
    centers=[M[h]]
    dist=t.full((n,),1e8,device=M.device,dtype=M.dtype)
    for _ in range(255):
        dist=t.minimum(dist,(M-centers[-1]).square().sum(1))
        h=t.multinomial(dist,1,generator=g)
        centers.append(M[h])
    C=t.cat(centers)
    last=None
    for i in range(30):
        z=nearest(M,C)
        if last is not None and t.equal(z,last):break
        a=t.zeros(256,len(M),device=M.device,dtype=M.dtype)
        a[z,t.arange(len(z),device=M.device)]=1
        n=a.sum(1,keepdim=True)
        C=t.where(n>0,(a@M)/n.clamp_min(1),C)
        last=z
    z=nearest(M,C)
    return C,z,dict(steps=i+1,live=len(z.unique()),error=float((M-C[z]).square().sum(1).mean()))


def hamming(M,q,seed,centered):
    X=fn.normalize(M)
    Y=fn.normalize(q)
    if centered:
        mu=X.mean(0)
        X,Y=X-mu,Y-mu
    U=t.linalg.eigh(X.T@X).eigenvectors[:,-8:].flip(1)
    g=t.Generator(device=X.device).manual_seed(seed)
    R=t.linalg.qr(t.randn(8,8,generator=g,device=M.device,dtype=M.dtype)).Q
    Z=U@R.T
    bits=t.arange(8,device=X.device)
    B=((t.arange(256,device=X.device)[:,None]>>bits)&1).double()
    def encode(P):
        return ((P>=.5).long()*(1<<bits)).sum(1).byte().long()
    bd=encode((X@Z).sigmoid())
    p=(Y@Z).sigmoid()
    bq=encode(p)
    return bd,bq,-t.cdist(B,B,p=1),-t.cdist(p,B,p=1)


def evaluate_lists(S,codes,L,Y,j,perms):
    assert t.equal(codes,codes.byte().long())
    n=len(L)
    labels=t.arange(int(Y.max())+1,device=Y.device)
    stop=n if j=='1' else 200
    cut=100 if j=='1' else 200
    scores=[]
    rank=t.arange(1,stop+1,device=Y.device)
    for pi in perms:
        ix=S[:,codes[pi]].argsort(descending=True,stable=True,dim=1)[:,:stop]
        a=L[pi][ix]
        rows=[]
        for c in labels.split(6):
            y=(a[None]==c[:,None,None]).float()
            cum=y.cumsum(2)
            ap=(y*cum/rank).sum(2)*100/cum[:,:,-1].clamp_min(1)
            rows.append(t.stack([ap,cum[:,:,cut-1]*(100/cut)],2))
        scores.append(t.cat(rows))
    return t.stack(scores).double()


def real(S,codes,L,Y,j,perms):
    res=[]
    for pi in perms:
        rows=[]
        for i in range(0,len(S),512):
            rows.append(measure(S[i:i+512,codes[pi]],L[pi],Y[i:i+512],j))
        res.append(t.cat(rows))
    return t.stack(res).double()


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    M,q,a,code,U=addr(Q,G,T)
    split=solve(M,code,'size')[0]
    ids,f,n,D,_=compress(M,split)
    names,_,gl,_,y=paths('sketchy_'+j)
    L,Y=gl.cuda(),y.cuda()
    perms=[t.tensor(np.random.default_rng(s).permutation(len(M)),device=M.device) for s in range(42,47)]
    rows={}
    out=dict(seeds=[],device=t.cuda.get_device_name())
    def record(k,x):
        rows.setdefault(k,[]).append(x.cpu())
    def lists(C,ix):
        return evaluate_lists(C,ix,L,Y,j,perms)
    def by_id(k,sc,c):
        assert t.equal(c,c.byte().long())
        record(k,sc[:,Y,c])
    def by_vec(k,S,ic):
        record(k,real(S,ic,L,Y,j,perms))
    vt=lists(D.T,f)
    by_id('test',vt,a)
    by_id('raw',vt,q.argmax(1))
    by_id('diag',vt,(q*(M-M.mean(0)).norm(dim=0)).argmax(1))
    by_vec('soft',q@D.T,f)
    for s in [42,43,44]:
        C,ic,info=lloyd(M,s)
        out['seeds'].append(info)
        ix=nearest(q,C)
        alt=(q@fn.normalize(C).T).argmax(1)
        pp=lists(C@C.T,ic)
        by_id('vq',pp,ix)
        by_id('cosid',pp,alt)
        by_id('cos',lists(fn.normalize(C)@fn.normalize(C).T,ic),alt)
        by_vec('softvq',q@C.T,ic)
        by_id('wordvq',lists(C.T,ic),a)
        p=lists(C@D.T,f)
        by_id('vqword',p,ix)
        by_id('cosword',p,alt)
        for centered,label in [(False,'hash'),(True,'center')]:
            b,u,H,P=hamming(M,q,s,centered)
            by_id(label,lists(H,b),u)
            by_vec(label+'_asymmetric',P,b)
        print(j,s,info,{k:round(float(x[-1][:,:,0].mean()),3) for k,x in rows.items()})
    out['values']={k:[a.mean(1)[:,0].tolist() for a in x] for k,x in rows.items()}
    r={k:t.cat(x).mean(0) for k,x in rows.items()}
    r['fp']=fp_rows(j,V,m,L,y)
    out.update(report(r,names,y,'test',('fp','raw','diag','vq','cos','wordvq','soft','softvq')))
    out.update(peak=t.cuda.max_memory_allocated())
    assert abs(out['metrics']['test'][0]-[81.945,76.238][int(j)-1])<.003
    save('address_controls',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
