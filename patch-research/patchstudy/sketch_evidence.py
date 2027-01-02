"""Signed change in two-view ranking. Additivity checked at each sketch."""
from direct_core import features,post,labels,init,save,t,np,verified,interval,independent
from ranking_depth import measure,metrics
from template_retention import report
from itertools import permutations
from pathlib import Path
import time,multiprocessing as mp,json

K=16
KEYS=('p376','weak','high','all_up','down','no_high','no_weak','test')
CHECK=('test','p376','weak','no_weak','restored','shuffled','disk_test','mirror_test')
TAGS=('','disk_','mirror_')


def scores(q,z,p):
    idx=q.argsort(dim=1,descending=True,stable=True)
    a,r=idx[:,:K],idx[:,K:]
    d=(z-q)/2
    pos=d.clamp_min(0)
    h=pos.gather(1,a)
    weak=pos.clone().scatter_(1,a,0.)
    rank=weak.gather(1,r).sort(dim=1,descending=True).values
    perm=t.tensor(np.random.default_rng(42).permutation(r.shape[1]),device=r.device)
    left=q@p.T
    w=weak@p.T
    up=t.zeros_like(pos).scatter_(1,a,h)@p.T
    neg=d.clamp_max(0)@p.T
    anchor=left+up+neg
    assert anchor.min()>0
    s={k:left+(w if i&1 else 0)+(up if i&2 else 0)+(neg if i&4 else 0) for i,k in enumerate(KEYS)}
    s['restored']=anchor+t.zeros_like(pos).scatter_(1,r,rank)@p.T
    s['shuffled']=anchor+t.zeros_like(pos).scatter_(1,r[:,perm],rank)@p.T
    s['test']=((q+z)/2)@p.T
    return s,t.stack([weak.sum(1),h.sum(1),-d.clamp_max(0).sum(1)],1)


def official(k):
    it=metrics.metric_batches(zip(ranks[k],ys),ls,0 if split=='1' else 200,100 if split=='1' else 200,1)
    kd=100*t.cat(list(it)).double()
    err=float((kd-rows[k][:,[int(split)-1,int(split)+1]]).abs().max())
    assert err<.001
    return dict(n=len(ys),mean=kd.mean(0).tolist(),err=err)


def phi(rows,tag,j):
    f=[rows[tag+k][:,[int(j)-1,4]].numpy() for k in KEYS]
    z=np.zeros((3,*f[0].shape))
    for order in permutations(range(3)):
        k=0
        for b in order:
            u=k+(1<<b)
            z[b]+=(f[u]-f[k])/6
            k=u
    assert abs(z.sum(0)-(f[7]-f[0])).max()<1e-8
    return z


@t.inference_mode()
def run(j):
    global ranks,ys,ls,rows,split
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as d:
        assert d['keys'][7]=='disk'
        Z=t.tensor(d['q'][:,[0,7]],device=T.device)
        Z[d['mass'][:,0]==0]=Q[d['mass'][:,0]==0,None]
    file='mirror'+j+'.npy'
    hashes[file]=verified((file,'mirror_encode'))
    Z=t.cat([Z,t.tensor(np.load(file)[:,1:2],device=T.device)],1)
    def check(x,y):
        q,z=x.chunk(2,1)
        s,_=scores(post(q.double(),T),post(z.double(),T),post(y.double(),T))
        return t.stack(list(s.values())).sum(0)
    ck=independent(check,t.cat([Q,Z[:,0]],1),B)
    assert max(ck['max_abs'])<1e-10
    names,L,Y,pi=labels(j)
    ys,ls,split=Y.cpu(),L.cpu(),j
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in CHECK}
    rows={}
    mass={tag:[] for tag in TAGS}
    for i in range(0,len(Q),320):
        sl=slice(i,i+320)
        q=post(Q[sl].double(),T)
        rows.setdefault('fp',[]).append(measure((F[sl]@H.T)[:,pi],L,Y[sl],False)[0])
        for tag,src in zip(TAGS,Z[sl].unbind(1)):
            s,m=scores(q,post(src.double(),T),P)
            assert (m[:,0]+m[:,1]-m[:,2]).abs().max()<1e-10
            mass[tag].append(m.cpu())
            for key,u in s.items():
                k=tag+key
                if tag and key=='p376':continue
                a,r=measure(u[:,pi],L,Y[sl],k in ranks)
                rows.setdefault(k,[]).append(a)
                if r is not None:ranks[k][sl]=r
            del s
    out=report(j,names,rows,L,Y,ck,hashes)
    rows={k:t.cat(v) for k,v in rows.items()}
    old='open_eval_'+j+'.json'
    hashes[old]=verified((old,'open_eval'))
    ref=json.loads(Path(old).read_bytes())['metrics']
    out['repeat']={k:out['metrics'][k][0]-ref[other][0] for k,other in
                   [('fp','fp'),('p376','p376'),('test','test'),('disk_test','disk'),('mirror_test','mirror')]}
    assert max(map(abs,out['repeat'].values()))<.001
    for tag in TAGS[1:]:rows[tag+'p376']=rows['p376']
    y=ys.numpy()
    def stats(z):
        return [[interval(v,y) for v in a.T] for a in z]
    full=phi(rows,'',j)
    out['contrib']={tag+'test':stats(phi(rows,tag,j)) for tag in TAGS}
    out['gap']={tag+'test':stats(full-phi(rows,tag,j)) for tag in TAGS[1:]}
    out['mass']={tag+'test':t.cat(v).mean(0).tolist() for tag,v in mass.items()}
    print(j,out['contrib']['test'])
    with mp.get_context('fork').Pool(processes=len(ranks)) as pool:
        out['kd']=dict(zip(ranks,pool.map(official,list(ranks))))
    ranks.clear()
    out.update(k=K,workers=len(CHECK),seconds=time.monotonic()-start)
    save('sketch_evidence',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
