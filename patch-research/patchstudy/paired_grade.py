"""Full gallery direct binary name test with ex post inversion accounting."""
from direct_core import features,post,labels,init,save,t,np,verified,interval
from ranking_depth import measure
from template_retention import report
from direct_verify import pixels,replay
from gallery import load
from paired_names import build,prebuild,compare,check_code,NAMES,K
from error_triad import allocate,tags,BITS
import time

CHECK=('fp','p376','two',*NAMES)


def losses(j,rows,ranks,names,Y,L,P,Q,pi,T):
    ids,sha=tags(names,Q.device)
    p=P[:,ids.clamp_min(0)][pi]
    q=t.cat([post(x.double(),T)[:,ids.clamp_min(0)] for x in Q.split(256)])
    parts={}
    maxerr=0.
    col=int(j)-1
    for key in ('p376','test'):
        a=[]
        for i in range(0,len(Q),160):
            sl=slice(i,i+160)
            order=ranks[key][sl].cuda().argsort(dim=1,descending=True)
            if col:order=order[:,:200]
            z,e=allocate(order,Y[sl],L,q[sl],p,ids,i==0)
            maxerr=max(maxerr,e)
            a.append(z.cpu())
        parts[key]=t.cat(a).numpy()
        maxerr=max(maxerr,float(np.max(abs(parts[key].sum(1)+rows[key][:,col].numpy()-100))))
    assert maxerr<1e-7
    diff=parts['test']-parts['p376']
    y=Y.cpu().numpy()
    return dict(terms={k:v.mean(0).tolist() for k,v in parts.items()},error=maxerr,labels_sha=sha,
                change={k:interval(diff[:,i],y) for i,k in enumerate(BITS)})


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    packed=prebuild(P)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    def score(x,y):
        return compare(build(post(x[1].double(),T)),build(post(y[2].double(),T)))['test']
    def ref(iq):
        return compare(build(post(Q[iq].double(),T)),packed)['test']
    ck=pixels(j,v,score,ref)
    ck['exact']=check_code(post(Q[:17].double(),T),P[:21])
    names,L,Y,pi=labels(j)
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in CHECK}
    rows={}
    stats=[]
    for i in range(0,len(Q),192):
        sl=slice(i,i+192)
        q=post(Q[sl].double(),T)
        d=compare(build(q),packed)
        assert float(d['test'].min())>=0 and float(d['test'].max())<=1+1.e-12
        stats.append(t.stack([(d['D']==0).double().mean(1),d['test'].mean(1)],1))
        d.update(p376=q@P.T,two=((q+post(Z[sl].double(),T))*.5)@P.T,fp=F[sl]@H.T)
        for k,z in d.items():
            a,h=measure(z[:,pi],L,Y[sl],True)
            rows.setdefault(k,[]).append(a)
            ranks[k][sl]=h
        if i%3840==0:print(j,i,round(time.monotonic()-start,1))
    out=report(j,names,rows,L,Y,ck,hashes)
    rows={k:t.cat(a) for k,a in rows.items()}
    out['loss']=losses(j,rows,ranks,names,Y,L,P,Q,pi,T)
    print(j,{k:round(a[0],4) for k,a in out['metrics'].items()},out['loss']['change']['111'])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(workers=len(CHECK),stats=t.cat(stats).mean(0).tolist(),K=K,seconds=time.monotonic()-start)
    save('paired_grade',j,out)


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(j,v)
    print('DONE')
