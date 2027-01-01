"""Small deterministic tests with an independent Python ranking and AP calculation."""
import numpy as np
import torch as t
from itertools import combinations
from ce_rivaleval import batch, decision_masks, NAMES
from ce_rivals import candidates

def check():
    t.set_num_threads(1)
    rng=np.random.default_rng(42)
    tested=0
    for k in [4,10,20]:
        n=3*k
        for trial in range(3):
            Q=t.tensor(rng.random((12,7)),dtype=t.float32)
            M=t.tensor(rng.random((n,7)),dtype=t.float32)
            if trial==0:Q.zero_();M.fill_(1)
            w=Q.argmax(1)
            order,row,old,new=candidates(Q,M,w,k)
            tail=t.zeros((len(Q),k),dtype=t.long)
            tail[row,old]=new
            logratio=t.tensor(rng.normal(size=tail.shape))
            scores=t.tensor(rng.normal(size=(*tail.shape,8)))
            if trial==1:logratio.fill_(1);scores.fill_(1)
            scores[0].zero_()
            L=t.tensor(rng.integers(0,3,size=n));y=t.tensor(rng.integers(0,3,size=len(Q)))
            masks=decision_masks(tail,logratio,scores)
            assert (masks[:,:,10:].sum(1)==masks[:,:,1].sum(1)[:,None]).all()
            for j in '12':
                vals=batch(order,tail,logratio,scores,L,y,j).numpy()
                for h in range(len(y)):
                    initial=order[h].tolist()
                    s=(M@Q[h]).tolist()
                    Q0=Q[h].clone();Q0[w[h]]=0
                    alt=(M@Q0).tolist()
                    assert initial==sorted(range(n),key=lambda i:-s[i])
                    top=sorted(range(n),key=lambda i:-alt[i])[:k]
                    dropped=[a for a in initial[:k] if a not in top]
                    added=[b for b in top if b not in initial[:k]]
                    rows=[(initial.index(a),initial.index(b)) for a,b in zip(dropped,added)]
                    assert rows==[(i,int(tail[h,i])) for i in range(k) if tail[h,i]]
                    eligible=[a for a,b in rows if logratio[h,a]>0]
                    num=sum(int(scores[h,a,0]>0) for a in eligible)
                    for r,name in enumerate(NAMES):
                        ranked=initial.copy();win=loss=ns=0
                        if name=='qg':
                            chosen=[]
                        else:
                            kind=name.removeprefix('same_')
                            col=NAMES.index(kind)-1
                            def contrast(a):
                                return float(logratio[h,a] if kind=='flip' else scores[h,a,col])
                            if name.startswith('same_'):
                                chosen=sorted(eligible,key=lambda a:-contrast(a))[:num]
                            else:
                                chosen=[a for a in eligible if contrast(a)>0]
                        assert sorted(chosen)==np.flatnonzero(masks[h,:,r].numpy()).tolist()
                        for a,b in rows:
                            if a not in chosen:continue
                            ns+=1
                            incr=int(L[ranked[b]]==y[h])-int(L[ranked[a]]==y[h])
                            win+=int(incr>0);loss+=int(incr<0)
                            ranked[a],ranked[b]=ranked[b],ranked[a]
                        rel=[i+1 for i,u in enumerate(ranked[:n if j=='1' else k]) if L[u]==y[h]]
                        ap=100*sum((i+1)/pos for i,pos in enumerate(rel))/max(1,len(rel))
                        assert abs(vals[h,r,0]-ap)<.00005
                        assert list(vals[h,r,3:])==[win,loss,ns]
                        tested+=1
    print('independent ranking and AP checks',tested)

def check_bounds():
    count=0
    for c in range(1,9):
        for g in range(c+1):
            for b in range(c-g+1):
                effects=[1]*g+[-1]*b+[0]*(c-g-b)
                assert g-max(g-b,0)==min(g,b)
                for m in range(c+1):
                    gains=[sum(v) for v in combinations(effects,m)]
                    assert max(gains)==min(g,m)-max(0,m+b-c)
                    assert abs(np.mean(gains)-m*(g-b)/c)<1e-10
                    count+=1
    print('hit bound and expected random hit change',count,'verified')

if __name__=='__main__':
    check()
    check_bounds()
