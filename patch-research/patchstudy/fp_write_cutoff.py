"""Attribute the diagnostic split difference without choosing another retrieval score."""
from fp_shared_write import encode,verify,KEYS
from pair_language import shots,grade,earlier
from direct_core import features,labels,t,np,interval,save,init
from shared_rival_limit import reference
from fp_reflect_encode import Readouts,load,paths,Images,data
from direct_verify import replay
import hashlib,time,cv2


def group(rows,y,mask):
    cl=y[mask]
    u={k:v[mask] for k,v in rows.items()}
    D=u['remove']-u['fp']
    return dict(n=len(cl),classes=len(np.unique(cl)),metrics={k:v.mean(0).tolist() for k,v in u.items()},
        vs_fp=[interval(d,cl) for d in D.T],cutoff=interval(D[:,1]-D[:,0],cl),
        denominator=interval(D[:,1]-D[:,10],cl),
        constant_denominator=interval(D[:,10]-D[:,0],cl))


def run(j,m,shared):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    old=earlier(j,sha,'fp_shared_write')
    T=T.double()
    s=reference(f,Q,None,h,B,T)
    ck=shots(j,m,reference,s,T)
    names,L,Y,pi=labels(j)
    _,g,_,qs,_=paths('sketchy_'+j)
    digest=hashlib.sha256()
    vec=[]
    for raw in data.threaded_batches(Images(qs),96,10,True):
        digest.update(raw.numpy())
        vec.append(encode(m,raw.cuda(non_blocking=True)))
    v=t.cat(vec)
    assert digest.hexdigest()==old['check']['rgb'] and float((v[:,0]-f).abs().max())<2.e-4
    for k,z in zip(KEYS,v[:,1:].unbind(1)):
        s[k]=z@h.T
    ck['pixel']=verify(j,m,s)
    scores={k:s[k] for k in ('fp','remove','p376')}
    s.clear()
    rows,ranks,metrics,maps,_,_=grade(j,scores)
    for k in metrics:assert abs(np.subtract(metrics[k],old['metrics'][k])).max()<1.e-6
    # Reuse the same rank scores, including the stable order of every tie.
    for k in rows:
        expected=old['kd'][k]
        assert abs(np.subtract(metrics[k][:2],expected['mean'])).max()<.001
    other='2' if j=='1' else '1'
    kd=replay(other,rows,ranks,L,Y)
    print(j,'cross depth KD',kd,flush=True)
    y=Y.cpu().numpy()
    iq=[i for i,q in enumerate(qs) if q.parent.name in shared]
    ig=[i for i,p in enumerate(g) if p.parent.name in shared]
    mask=np.isin(np.arange(len(qs)),iq)
    assert mask.sum()==2231 and len(ig)==2205
    arr={k:a.numpy() for k,a in rows.items()}
    out={k:group(arr,y,u) for k,u in [('all',y>=0),('shared',mask),('other',~mask)]}
    ids=[hashlib.sha256(('\n'.join(str(fs[i]) for i in idx)).encode()).hexdigest() for fs,idx in [(qs,iq),(g,ig)]]
    common={k:z[iq][:,ig].cpu() for k,z in scores.items()}
    D=arr['remove']-arr['fp']
    detail={n:dict(n=int((y==i).sum()),all=float(D[y==i,0].mean()),cap=float(D[y==i,1].mean()))
            for i,n in enumerate(names)}
    print(j,'effects',{k:[round(d[0],4) for d in a['vs_fp'][:2]] for k,a in out.items()},flush=True)
    res=dict(groups=out,by_class=detail,inputs=sha,check=ck,shared_ids=ids,shared_positives=len(ig),
        new_kd=kd,official_original={k:old['kd'][k] for k in rows},loader_workers=10,seconds=time.monotonic()-start)
    return res,common


def decompose(a,b):
    def sub(z,key):
        g=z['groups'][key]
        return np.array([u[0] for u in g['vs_fp'][:2]])
    f=sub(a,'all')
    x=sub(a,'shared')
    y=sub(b,'shared')
    h=sub(b,'all')
    first=[f[1]-f[0],x[1]-f[1]+h[1]-y[1],y[1]-x[1]]
    last=[h[1]-h[0],x[0]-f[0]+h[0]-y[0],y[0]-x[0]]
    effect=h[1]-f[0]
    assert max(abs(sum(v)-effect) for v in [first,last])<1.e-9
    return dict(order=['cutoff','composition','gallery_on_shared'],cutoff_first=first,cutoff_last=last,
        mean=np.mean([first,last],axis=0).tolist(),gap=effect)


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    m=Readouts(load())
    shared=set(paths('sketchy_1')[0])&set(paths('sketchy_2')[0])
    assert len(shared)==4
    with t.inference_mode():
        a,c=run('1',m,shared)
        b,d=run('2',m,shared)
        assert a['shared_ids']==b['shared_ids']
        err={k:float(abs(c[k]-d[k]).max()) for k in c}
        print('cross-gallery score error',err,flush=True)
        assert max(err.values())<2.e-4
        result=decompose(a,b)
        print('attribution',result,flush=True)
        save('fp_write_cutoff','both',dict(ext1=a,ext2=b,shared_error=err,effect=result,seed=42,
             bootstrap_by_class=10000,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))
    print('DONE')
