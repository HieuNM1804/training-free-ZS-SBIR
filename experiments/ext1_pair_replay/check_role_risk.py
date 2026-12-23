"""Exhaustive positive-negative triples and hand-computed weighted AUC."""
from .role_b1risk import t,np,prepare,assign,contrast


def test():
    t.set_num_threads(1)
    gen = t.Generator().manual_seed(42)
    y = t.arange(5).repeat_interleave(9)
    fold = t.tensor([-1,-1,-1,0,0,1,1,2,3]).repeat(5)
    s = t.where(fold!=-1)[0].repeat(2)
    s = t.cat([s,s[:11]])
    order = t.stack([t.randperm(len(y),generator=gen) for _ in range(4)])
    obs = t.randint(-2,3,(len(s),5),generator=gen).double()
    for c in (0,3):
        base = prepare(order,c,y)
        for qf in range(4):
            total = t.zeros(4,dtype=t.double)
            for f in range(4):
                if f==qf:
                    continue
                r = t.randint(-3,4,(len(y),5),generator=gen).double()
                v = assign(base,c,y,fold,qf,f,r)
                expected = t.zeros_like(v)
                for b,item in enumerate(order.tolist()):
                    for k,i in enumerate(item):
                        if y[i]!=c:
                            continue
                        for j in item[:k]:
                            d = int(y[j])
                            if d==c:
                                continue
                            choices = {0,1,2,3}-{qf,int(fold[i]),int(fold[j])}
                            if f in choices:
                                expected[b,d,int(r[i,c]>r[i,d]),int(r[j,d]>r[j,c])] += 1/(9*(k+1)*len(choices))
                t.testing.assert_close(v,expected,rtol=0,atol=1.e-12)
                total += v.sum((1,2,3))
            hit = y[order]==c
            ap = (hit.cumsum(1)*hit/t.arange(1,len(y)+1,dtype=t.double)).sum(1)/9
            t.testing.assert_close(total,1-ap,rtol=0,atol=1.e-12)
    words = t.tensor([0,0,2,4,3])
    win,pct = contrast(obs,s,y,fold,1,words,0)
    for d in range(1,5):
        gap = obs[:,words[0]]-obs[:,words[d]]
        t.testing.assert_close(win[:,d],gap>0)
        subset = s[(y[s]==d)&(fold[s]!=1)].unique()
        brute = t.stack([((gap[:,None]-gap[s==i]).sign()+1).mean(1)/2 for i in subset]).mean(0)
        t.testing.assert_close(pct[:,d],brute)
    print('AP budget over all disjoint anchor folds, ordered triples and conditional AUC OK')


if __name__=='__main__':
    test()
