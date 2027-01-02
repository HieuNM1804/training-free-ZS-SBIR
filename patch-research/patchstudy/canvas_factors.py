"""Factorial audit with no tuned coefficient or use of other photos at inference."""
from itertools import permutations
from canvas_span import basis
from direct_ablation import inputs,verify,grade,record,earlier,main,deltas,time,t,np,means

N,S,P=1,2,4
KEYS=('fp_four','N','S','NS','P','NP','SP','NSP')


def pair(z,V):
    x=z.double()
    h=x-x@V.T@V
    r=h.norm(dim=-1,keepdim=True)
    assert r.min()>1.e-6
    return {(i,j):((h if i else x)/(r if j else 1)).float() for i in (False,True) for j in (False,True)}


def score(u,H,b):
    x=pair(u[:,:,0],b[1])
    h=pair(H,b[1])
    return {k:means(x[bool(i&N),bool(i&S)])['four']@h[bool(i&N),bool(i&P)].T for i,k in enumerate(KEYS)}


def analyze(maps,y):
    m=[maps[k] for k in KEYS]
    share={i:np.zeros_like(m[0]) for i in (N,S,P)}
    for order in permutations(share):
        v=0
        for i in order:
            share[i]+=(m[v+i]-m[v])/6
            v+=i
    error=float(abs(sum(share.values())-(m[-1]-m[0])).max())
    assert error<1.e-9
    d={KEYS[i]:a for i,a in share.items()}
    d['N_P']=((m[5]-m[4]-m[1]+m[0])+(m[7]-m[6]-m[3]+m[2]))/2
    d.update({KEYS[i]+'_last':m[7]-m[7-i] for i in share})
    effects={k:deltas(z,y) for k,z in d.items()}
    print('shares',{k:[round(x,4) for x in a[0]] for k,a in effects.items()},flush=True)
    return dict(effects=effects,additivity_error=error,
                vs_four={k:deltas(msg-m[0],y) for k,msg in maps.items() if k!='fp_four'})


def run(j,m):
    start=time.monotonic()
    u,H,sha=inputs(j)
    prior=earlier(j,sha,'canvas_span')
    s=score(u,H,basis(m))
    ck=verify(j,m,u,H,s,score,basis)
    print(j,'locked',max(ck['max_abs'].values()),flush=True)
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    for k,b in [('fp_four','fp_four'),('NSP','span_four')]:
        assert abs(np.subtract(metrics[k],prior['metrics'][b])).max()<1.e-7
    extra=analyze(maps,Y.cpu().numpy())
    record('canvas_factors',j,sha,ck,metrics,rows,ranks,L,Y,start,**extra)


if __name__=='__main__':main(run)
