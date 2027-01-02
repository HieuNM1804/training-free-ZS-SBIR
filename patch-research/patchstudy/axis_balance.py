"""Balanced sign choice. Same source and held-out AP endpoints as patch_axis."""
from patch_axis import *


def signs(pred,mats,x,loc,classes,c,k):
    y=t.tensor(classes[loc],device=x.device)
    ind=(x[:,1:]*x[:,:1]).sum(2).argsort(dim=1,descending=True,stable=True)[:,:k]
    take=lambda a:a.gather(1,ind)
    z=t.nn.functional.one_hot(y).double().T
    n=z.sum(1)
    use=dict(language=pred['language'],image=pred['image'],inverse=-pred['image'])
    out={}
    for name,col in use.items():
        p=take(col)
        bad=(p.sum(0,True)-(z@p)[y])/(len(p)-n[y,None])
        avg=p.mean(1,True)
        buf=[]
        ok=[]
        for a,b in mats:
            orig,reflect=[take(v[:,1:,c]) for v in (a,b)]
            d=orig-reflect
            sign=d.sign()
            yes=d>1.e-8
            no=d< -1.e-8
            valid=yes.any(1)&no.any(1)
            def balanced(a):
                return 50+25*((a*yes).sum(1)/yes.sum(1).clamp_min(1)-(a*no).sum(1)/no.sum(1).clamp_min(1))
            stats=dict(pos=(50+50*p).mean(1),correct=(50+50*sign*p).mean(1),always_mirror=(50-50*sign).mean(1),
                accuracy_vs_mirror=(50*sign*(p+1)).mean(1),accuracy_vs_shuffled=(50*sign*(p-avg)).mean(1),
                accuracy_vs_other=(50*sign*(p-bad)).mean(1),gain_vs_mirror=(.5*d*(p+1)).mean(1),
                gain_vs_shuffled=(.5*d*(p-avg)).mean(1),gain_vs_other=(.5*d*(p-bad)).mean(1),
                ap=(.5*(orig+reflect)+.5*d*p).mean(1),balanced=balanced(p),balanced_vs_other=balanced(p)-balanced(bad))
            buf.append(t.stack(list(stats.values()),1).cpu().numpy())
            ok.append(valid.cpu().numpy())
        trials=np.concatenate(buf)
        valid=np.concatenate(ok)
        ids=np.tile(loc,2)
        def agg(vals,mask):
            m=np.bincount(ids[mask],minlength=len(classes))
            v=m>0
            a=np.bincount(ids[mask],weights=vals[mask],minlength=len(classes))
            return interval(a[v]/m[v],classes[v])
        result={key:agg(v,valid if key.startswith('balanced') else np.ones_like(valid)) for key,v in zip(stats,trials.T)}
        out[name]=dict(n=int(valid.sum()),n_source=len(np.unique(ids[valid])),**result)
    return out


@t.inference_mode()
def run(j):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    x=V.contiguous().cuda()
    prev=earlier(j,sha,'patch_axis')
    assert t.equal(x[:,0],f)
    pred,mirror,errors=evidence(x,Q,T)
    print(j,'predictions fixed',errors,flush=True)
    _,files,gl,qs,y=paths('sketchy_'+j)
    _,L,Y,pi=labels(j)
    gl=gl.numpy()
    src,loc,wrong,alt=sources(files,qs,gl,y.numpy())
    folds,info=partition(j,files,gl,pi)
    assert info==prev['partition']
    mats=[]
    kd=[]
    gt=t.tensor(gl,device=x.device)
    for i,subset in enumerate(folds):
        a=[]
        for k,v in enumerate((x,mirror)):
            b,test=audit(v,h[subset],gt[subset],Y)
            kd.append(test)
            a.append(b)
            print(j,i,k,test,flush=True)
        assert t.equal(a[0][:,0],a[1][:,0])
        mats.append(a)
    out={}
    for c,name in enumerate(('all','200')):
        out[name]={}
        for k in (49,12):
            z=signs(pred,mats,x,loc,gl[src],c,k)
            if k==49:
                for method in ('image','language'):
                    assert abs(z[method]['correct'][0]-prev['diagnostic_only'][name]['all'][method+'_accuracy'][0])<1.e-6
            out[name][str(k)]=z
            print(j,name,k,{a:[round(v[n][0],2) for n in ('pos','correct','balanced','gain_vs_mirror',
                'gain_vs_shuffled','gain_vs_other')] for a,v in z.items()},flush=True)
    save('axis_balance',j,dict(inputs=sha,diagnostic_only=out,partition=info,kd_audit=kd,seed=42,
        bootstrap_by_class=10000,seconds=time.monotonic()-start,workers=10,geometry_errors=errors,
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
