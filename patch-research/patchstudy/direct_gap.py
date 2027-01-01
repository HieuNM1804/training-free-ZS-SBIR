"""Factorial interventions on both readouts and the comparison rule."""
from direct_core import (features,labels,post,evaluate,independent,summarize,interval,permutations,init,save,t,np)
from scipy.stats import hypergeom


def components(rows):
    total=np.zeros((3,*rows[0].shape))
    for order in permutations([0,1,2]):
        m=0
        for p in order:
            nxt=m|(1<<p)
            total[p]+=(rows[nxt]-rows[m])/6
            m=nxt
    assert np.max(np.abs(total.sum(0)-(rows[7]-rows[0])))<1e-7
    return total


def describe(rows,parts,y,N,cnt):
    d={}
    rand=200*cnt/N
    threshold=hypergeom.ppf(.95,N,cnt,200)
    for name,i,z in [('fp_only',0,7),('p376_only',7,0)]:
        keep=(rows[i][:,4]>0)&(rows[z][:,4]==0)
        v=rows[i][keep]
        d[name]=dict(n=int(keep.sum()),classes=len(np.unique(y[keep])),
           expected=float(rand[keep].mean()),over95=float((v[:,4]>threshold[keep]).mean()),
           at_least_10=int((v[:,4]>=10).sum()),at_least_100=int((v[:,4]>=100).sum()),
           quantiles=np.quantile(v[:,[4,3,0,5]],[.1,.25,.5,.75,.9],axis=0).tolist(),
           mean=v.mean(0).tolist(),bad=rows[z][keep].mean(0).tolist(),
           all_factors=parts[:,keep].mean(1).tolist(),
           recovered=[int((r[keep,4]>0).sum()) for r in rows])
    d['both_miss']=int(((rows[0][:,4]==0)&(rows[7][:,4]==0)).sum())
    d['both_hit']=int(((rows[0][:,4]>0)&(rows[7][:,4]>0)).sum())
    return d


@t.inference_mode()
def run(j):
    F,H,Q,B,U,V,hashes=features(j)
    names,L,Y,pi=labels(j)
    T=U.double()
    sketch=(F,Q)
    photo=(H,B)
    emb=lambda x:post(x.double(),T)
    checks={}
    photos=[emb(x) for x in photo]
    rows=[[] for _ in range(8)]
    for i in range(8):
        f=lambda x,y:emb(x)@emb(y).T if i&4 else x.double()@y.double().T
        checks[str(i)]=independent(f,sketch[i&1],photo[(i>>1)&1])
        assert max(checks[str(i)]['max_abs'])<1e-10
    for start in range(0,len(Y),512):
        sl=slice(start,start+512)
        sk=[x[sl] for x in sketch]
        lang=[emb(x) for x in sk]
        for i in range(8):
            a,b=i&1,(i>>1)&1
            s=lang[a]@photos[b].T if i&4 else sk[a]@photo[b].T
            rows[i].append(evaluate(s[:,pi],L,Y[sl],j).cpu())
    r=[t.cat(x).double().numpy() for x in rows]
    y=Y.cpu().numpy()
    parts=components(r)
    effects=[[interval(x[:,c],y) for c in [0,2,4,3]] for x in parts]
    d=summarize({str(i):a for i,a in enumerate(r)},y,'0')
    d.update(device=t.cuda.get_device_name(),inputs=hashes,checks=checks,effects=effects,
       n=len(Y),gallery=len(H),peak=t.cuda.max_memory_allocated(),
       groups=describe(r,parts,y,len(L),t.bincount(L)[Y].cpu().numpy()))
    for i,target in [(0,[69.159,64.692]),(7,[76.442,75.322])]:
        assert abs(d['metrics'][str(i)][0]-target[int(j)-1])<.003
    print(j,np.round(np.array(list(d['metrics'].values())),3).tolist())
    print(j,[(k,v['n'],v['over95'],v['at_least_100']) for k,v in list(d['groups'].items())[:2]])
    save('direct_gap',j,d)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
