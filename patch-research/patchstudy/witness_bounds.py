"""Feasible fixed groups and word-wise upper bounds over all possible groups."""
from two_word import post,init,save,paths,measure,np,t,load_words,assess


def top(p,k=200):
    n,d=p.shape
    lo=[]
    hi=[]
    rival=[]
    for i in range(0,d,2048):
        b=p[:,i:i+2048].T.contiguous()
        r=b.argsort(dim=1,descending=True,stable=True)[:,:k]
        z=t.zeros(len(r),n,device=p.device,dtype=p.dtype).scatter_(1,r,1.)
        q=(z@p)/k
        ix=t.arange(len(b),device=p.device)
        self=q[ix,ix+i].clone()
        q[ix,ix+i]=-1
        worst,arg=q.max(1)
        lo.append(self-worst)
        hi.append(self)
        rival.append(arg)
    return list(map(t.cat,[lo,hi,rival]))


def describe(p):
    lo,hi,v=top(p)
    cut=lo.topk(64).values[-1]
    sel=hi.argsort(descending=True,stable=True)
    data={'k':200,'cut':float(cut),'not_pruned':int((hi>=cut).sum()),'direct_winners':int((lo>0).sum()),
          'upper':hi[sel[[31,63,127,255,511,1023,2047,4095,8191,16383]]].tolist()}
    return data


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    halves=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device).chunk(2)
    out={'device':t.cuda.get_device_name(),'stats':[]}
    for pool in [G,G[halves[0]],G[halves[1]]]:
        a=describe(post(pool,T).double())
        print(j,len(pool),a)
        out['stats'].append(a)
    save('witness_bounds',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
