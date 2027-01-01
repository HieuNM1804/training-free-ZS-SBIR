"""Factor a frozen joint vocabulary score and test moment-preserving surrogates."""
from pair_contrast import inputs
from cr_propose import file_hash
from cond_grade import measure,interval
from selcore import init,save
from gallery import paths
import torch as t
import numpy as np
from pathlib import Path
import math


def load_words(j):
    V,m,A,G=inputs(j)
    log=Path('ce_language.log').read_text()
    assert file_hash('t_ce.npy') in log and file_hash('p376_ce'+j+'.npz') in log
    archive=np.load('p376_ce'+j+'.npz')
    assert str(archive['rgb']) in Path('ce_tokens.log').read_text()
    T=t.tensor(np.load('t_ce.npy'),device=G.device)
    Q=t.tensor(archive['q'],device=G.device)
    B=t.tensor(archive['g'],device=G.device)
    return V,m,A,G,Q,B,T


def mix(T,seed):
    rng=t.Generator(device=T.device).manual_seed(seed)
    def perm(x):return x[t.randperm(len(x),generator=rng,device=x.device)]
    x=perm(T)
    n=(len(x)//4)*4
    for _ in range(16):
        z=x[:n].view(-1,4,x.size(1))
        x[:n]=(z.sum(1,keepdim=True)*.5-z).reshape(n,-1)
        x=perm(x)
    return x


def gram(T):
    u=T.double()
    return u.T@u/len(T)


def summarize(scores,Y,method):
    y=Y.cpu().numpy()
    a={k:s.double().cpu().numpy() for k,s in scores.items()}
    return dict(metrics={k:x.mean(0).tolist() for k,x in a.items()},
        diff={k:interval(a[method][:,0]-x[:,0],y) for k,x in a.items() if k!=method})


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,U=load_words(j)
    _,_,gl,_,labels=paths('sketchy_'+j)
    L,Y=gl.cuda(),labels.cuda()
    T=U-U.mean(0)
    C=gram(T)
    R=(90**2*C).float()
    n=len(T)
    def score(q,g,temp=90):
        p=(q*temp)@g.T
        return p.softmax(1)
    M=score(B,T)
    Mneg=score(-B,T)
    rows={}
    def update(k,s,y):
        rows.setdefault(k,[]).append(measure(s,L,y,j))
    maxerr=t.zeros(2,device='cuda')
    for start in range(0,len(Q),512):
        sl=slice(start,start+512)
        q=Q[sl]
        y=Y[sl]
        plus=score(q,T)@M.T
        minus=score(-q,T)@Mneg.T
        log=t.log(plus*n)
        neg=t.log(minus*n)
        gauss=(q@R)@B.T
        raw=V[sl,0].cuda()
        if not start:
            u=T.double()
            a=90*(q[:12].double()@u.T)
            b=90*(B[:12].double()@u.T)
            k=lambda v:v.logsumexp(-1)-math.log(n)
            target=k(a[:,None]+b[None])-k(a)[:,None]-k(b)[None]
            maxerr[0]=(target-log[:12,:12]).abs().max()
            maxerr[1]=(gauss[:12,:12].double()-(a@b.T/n)).abs().max()
            assert maxerr.max()<1e-4
        for name,s in [('fp',raw@m.G.T),('clip',A[sl]@G.T),('qb',q@B.T),('real',plus),('negative',minus),
                        ('even',(log+neg)/2),('odd',(log-neg)/2),('cov',gauss),('residual',log-gauss)]:
            update(name,s,y)
    del M,Mneg
    verify=[]
    for seed in (42,43,44):
        D=mix(T,seed)
        err=float((gram(D)-C).norm()/C.norm())
        shift=float((D.mean(0)-T.mean(0)).abs().max())
        assert err<1e-5 and shift<1e-6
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
    out.update(n=len(Y),seeds=[42,43,44],mix_check=verify,max_errors=maxerr.tolist(),
               vocab=file_hash('t_ce.npy'),paired=file_hash('p376_ce'+j+'.npz'),device=t.cuda.get_device_name(),
               peak=t.cuda.max_memory_allocated())
    assert abs(out['metrics']['real'][0]-[76.4423,75.3222][int(j)-1])<.01
    print(j,{k:round(v[0],4) for k,v in out['metrics'].items()})
    save('word_geometry',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
