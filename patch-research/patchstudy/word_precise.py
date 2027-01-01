"""Re-run agreement in fp64 after the long inner product failed a float32 check."""
from word_geometry import load_words,init,gram,mix
from word_geometry import measure,summarize,file_hash,save,paths,t,math


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,U=load_words(j)
    _,_,gl,_,labels=paths('sketchy_'+j)
    L,Y=gl.cuda(),labels.cuda()
    T=U.double()-U.double().mean(0)
    C=gram(T)
    R=90**2*C
    n=len(T)
    rows={}
    def update(k,s,y):
        rows.setdefault(k,[]).append(measure(s,L,y,j))
    def score(q,g):
        return ((q.double()*90)@g.T).softmax(1)
    M=score(B,T)
    Mneg=score(-B,T)
    maxerr=t.zeros(2,device='cuda',dtype=t.float64)
    err32=0.
    for start in range(0,len(Q),512):
        sl=slice(start,start+512)
        q=Q[sl]
        y=Y[sl]
        plus=score(q,T)@M.T
        minus=score(-q,T)@Mneg.T
        log=t.log(plus*n)
        neg=t.log(minus*n)
        gauss=(q.double()@R)@B.double().T
        if not start:
            a=90*(q[:12].double()@T.T)
            b=90*(B[:12].double()@T.T)
            k=lambda v:v.logsumexp(-1)-math.log(n)
            target=k(a[:,None]+b[None])-k(a)[:,None]-k(b)[None]
            maxerr[0]=(target-log[:12,:12]).abs().max()
            maxerr[1]=(gauss[:12,:12]-(a@b.T/n)).abs().max()
            assert maxerr.max()<1e-10
            ref=U-U.mean(0)
            fp32=((90*q)@ref.T).softmax(1)@((90*B)@ref.T).softmax(1).T
            err32=float((t.log(fp32[:12,:12]*n)-target).abs().max())
            print(j,'errors',maxerr.tolist(),err32)
        assert plus.min()>0 and minus.min()>0
        for name,s in [('fp',V[sl,0].cuda()@m.G.T),('clip',A[sl]@G.T),('qb',q@B.T),('real',plus),
                        ('negative',minus),('even',(log+neg)/2),('odd',(log-neg)/2),('cov',gauss),('residual',log-gauss)]:
            update(name,s,y)
    del M,Mneg
    verify=[]
    for seed in (42,43,44):
        D=mix(T,seed)
        err=float((gram(D)-C).norm()/C.norm())
        shift=float((D.mean(0)-T.mean(0)).abs().max())
        assert err<1e-10 and shift<1e-12
        verify.append([err,shift,float(D.norm(dim=1).std())])
        M=score(B,D)
        for start in range(0,len(Q),512):
            sl=slice(start,start+512)
            update('mix'+str(seed),score(Q[sl],D)@M.T,Y[sl])
        del M
    full={k:t.cat(r) for k,r in rows.items()}
    full['mix']=t.stack([full['mix'+str(k)] for k in (42,43,44)]).mean(0)
    assert all(t.isfinite(a).all() for a in full.values())
    out=summarize(full,Y,'real')
    out.update(n=len(Y),seeds=[42,43,44],mix_check=verify,max_errors=maxerr.tolist(),fp32_log_error=err32,
               vocab=file_hash('t_ce.npy'),paired=file_hash('p376_ce'+j+'.npz'),device=t.cuda.get_device_name(),
               peak=t.cuda.max_memory_allocated())
    assert abs(out['metrics']['real'][0]-[76.4423,75.3222][int(j)-1])<.01
    print(j,{k:round(v[0],4) for k,v in out['metrics'].items()})
    save('word_precise',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
