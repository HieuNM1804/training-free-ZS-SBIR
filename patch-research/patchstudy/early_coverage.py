"""Exact first-occurrence analysis. Class IDs are accessed only after sorting."""
from direct_core import features,post,labels,init,save,t,np,verified,interval
from coherent_grade import residual
from scipy.stats import hypergeom
from pathlib import Path
import json,time

KEYS=('p376','fp','two','shift','broken','null')


def after(s,L,Y,nclass,col):
    order=s.argsort(dim=1,descending=True,stable=True)
    a=L[order]
    n,g=a.shape
    x=t.arange(1,g+1,device=s.device).expand(n,-1)
    r=t.full((n,nclass),g+1,device=s.device,dtype=t.int64)
    r.scatter_reduce_(1,a,x,'amin')
    v=r.sort(1).values
    assert (v[:,1:]>v[:,:-1]).all() and (v[:,-1]<=g).all()
    first=r.gather(1,Y[:,None])
    J=(v<first).sum(1)
    assert t.equal(v.gather(1,J[:,None]),first)
    h=(a==Y[:,None]).double()
    assert t.equal(h.argmax(1)+1,first[:,0])
    c=h.cumsum(1)
    cap=200 if col else g
    ap=100*(h[:,:cap]*c[:,:cap]/x[:,:cap]).sum(1)/c[:,cap-1].clamp_min(1)
    return t.cat([ap[:,None],c[:,[199,199 if col else 99]],J[:,None],v],1).cpu()


def decompose(a,b,y,white):
    n=len(a)
    def f(z):
        return 100.*(z>200) if white else z
    def g(v,r):return f(v[np.arange(n),r[:,3].astype(int)+4])
    u=g(a,a)
    v=g(b,b)
    pos=(g(a,b)-u+v-g(b,a))*.5
    speed=(g(b,a)-u+v-g(a,b))*.5
    assert np.array_equal(speed+pos,v-u)
    return dict(total=interval(v-u,y),ordinal=interval(pos,y),arrival=interval(speed,y),
                older_times=float(g(a,b).mean()),older_position=float(g(b,a).mean()))


def audit(m,y,threshold,col,ref):
    out={}
    a=m['p376']
    failed=a[:,1]==0
    strong=a[:,1]>threshold
    for k,b in m.items():
        n=len(b)
        ap,h,p,j=b[:,:4].T
        first=b[np.arange(n),4+j.astype(int)]
        assert np.array_equal(j==0,first==1)
        stats=[ap.mean(),p.mean()/(2 if col else 1),100.*np.mean(first>200),first.mean(),h.mean(),np.median(first)]
        assert np.max(abs(np.array(stats)-ref['metrics'][k]))<1.e-7,(k,stats,ref['metrics'][k])
        assert np.max(abs(np.array(stats[:2])-ref['kd'][k]['mean']))<1.e-4
        c=(b[:,4:]<=200).sum(1)
        x=(h>threshold)&failed
        out[k]=dict(metrics=stats,r1=interval(100.*(j==0),y),r10=interval(100.*(first<=10),y),
             j=interval(j+1,y),classes=interval(c,y),high=interval(100.*(h>threshold),y),
             dj=interval(j-a[:,3],y),dr1=interval(100.*((j==0)*1.-(a[:,3]==0)),y),
             first=decompose(a,b,y,False),white=decompose(a,b,y,True),
             oracle=interval(np.maximum(ap,a[:,0]),y),up=interval((ap-a[:,0]).clip(0),y),
             down=interval((a[:,0]-ap).clip(0),y),
             gained_ap_failed=interval((ap-a[:,0]).clip(0)*failed,y),
             failed=dict(n=int(failed.sum()),found=int((failed&(h>0)).sum()),strong=int(x.sum()),
                  first=int((failed&(j==0)).sum()),notfp=int((x&(m['fp'][:,1]<=threshold)).sum()),
                  median=float(np.median(h[failed])),classes=float(c[failed].mean()),j=float((j[failed]+1).mean())),
             lost=dict(n=int(strong.sum()),weak=int((strong&(h<=threshold)).sum()),blank=int((strong&(h==0)).sum())))
        print(k,stats[0],out[k]['j'][0],out[k]['first']['arrival'][0],out[k]['first']['ordinal'][0],out[k]['up'][0])
    return out


@t.inference_mode()
def run(j):
    start=time.monotonic()
    F,H,Q,B,T,V,sha=features(j)
    T=T.double()
    src='coherent_grade_'+j+'.json'
    sha[src]=verified((src,'coherent_grade'))
    ref=json.loads(Path(src).read_bytes())
    file='shift'+j+'.npy'
    sha[file]=verified((file,'coherent_encode'))
    u=t.tensor(np.load(file),device=T.device)
    file='open'+j+'.npz'
    sha[file]=verified((file,'open_encode'))
    with np.load(file) as z:
        Z=t.tensor(z['q'][:,0],device=T.device)
        Z[z['mass'][:,0]==0]=Q[z['mass'][:,0]==0]
    assert all(sha[k]==v for k,v in ref['inputs'].items() if k!='mapping')
    P=post(B.double(),T)
    C,D,E=[post(z,T) for z in u.unbind(1)]
    N=residual(D,E)[0]
    del E
    names,L,Y,pi=labels(j)
    col=int(j)-1
    m={k:[] for k in KEYS}
    # Use the exact same FP GEMM batches as coherent_grade.py, including the final block.
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        q=post(Q[sl].double(),T)
        z=post(Z[sl].double(),T)
        scores=dict(fp=F[sl]@H.T,p376=q@P.T,two=((q+z)*.5)@P.T,shift=q@C.T,broken=q@D.T,null=q@N.T)
        for k,s in scores.items():
            m[k].append(after(s[:,pi],L,Y[sl],len(names),col))
        if i%3840==0:print(j,i,round(time.monotonic()-start,1))
    y=Y.cpu().numpy()
    threshold=hypergeom.ppf(.95,len(L),np.bincount(L.cpu().numpy()),200)[y]
    out=audit({k:t.cat(v).numpy() for k,v in m.items()},y,threshold,col,ref)
    save('early_coverage',j,dict(rows=out,inputs=sha,seconds=time.monotonic()-start,
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
