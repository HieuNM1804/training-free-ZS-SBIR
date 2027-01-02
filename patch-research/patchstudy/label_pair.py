"""Post-hoc evaluator interventions. None of the altered rows is eligible for inference."""
from direct_core import features,post,labels,t,np,save,interval,init
from direct_ablation import earlier
from direct_verify import replay
from error_triad import tags
from ranking_depth import measure
import time


def rank(p,l):
    return (p>p.gather(1,l.clamp_min(0)[:,None])).sum(1)


def describe(rows,y,j,scope):
    base=rows['p376']
    result={}
    for k,v in rows.items():
        diff=(v-base).numpy()
        z=v.mean(0).tolist()
        result[k]=dict(ap_all=z[0],ap200=z[1],precision=z[int(j)+1],nohit=z[4],first=z[5],
          vs_p376=[interval(diff[:,i],y) for i in (0,1)],changed=int((abs(diff[:,int(j)-1])>1.e-6).sum()))
    print(j,scope,[(k,round(v['ap_all'],2),round(v['ap200'],2)) for k,v in result.items()],flush=True)
    return result


@t.inference_mode()
def run(j):
    start=time.monotonic()
    f,h,Q,B,T,_,sha=features(j)
    prev=earlier(j,sha,'error_triad')
    T=T.double()
    p=post(B.double(),T)
    q=t.cat([post(x.double(),T) for x in Q.split(512)])
    s=q@p.T
    fp=f@h.T
    print(j,'P376 scores frozen',flush=True)
    names,l,y,pi=labels(j)
    lut,sha['evaluation_names']=tags(names,T.device)
    assert lut[lut>=0].unique().numel()==int((lut>=0).sum())
    r=lut[y]
    c=lut[l]
    s=s[:,pi].contiguous()
    fp=fp[:,pi].contiguous()
    p=p[pi].contiguous()
    # Labels of individual images are consumed only by the following analysis.
    qf=t.cat([post(x.double(),T) for x in f.split(512)])
    ph=t.cat([post(x.double(),T) for x in h[pi].split(512)])
    iq=(r>=0)&(rank(qf,r)<rank(q,r))
    ip=(c>=0)&(rank(ph,c)<rank(p,c))
    qf[~iq]=q[~iq]
    ph[~ip]=p[~ip]
    out={'fp':fp,'p376':s,'better_named_sketch':qf@p.T,'better_named_photo':q@ph.T,'better_named_both':qf@ph.T}
    del ph,qf
    for k in ['better_named_sketch','better_named_photo','better_named_both']:out[k]=out[k].cpu()
    keepq,keepp=r>=0,c>=0
    ids=lut[lut>=0]
    qs,ps=q[:,ids],p[:,ids]
    qq=qs/qs.sum(1,True)
    pp=ps/ps.sum(1,True)
    tq=q.gather(1,r.clamp_min(0)[:,None])
    tp=p.gather(1,c.clamp_min(0)[:,None]).T
    valid=keepq[:,None]&keepp[None]
    for key,fn in [('sketch_name',lambda:p[:,r.clamp_min(0)].T),('photo_name',lambda:q[:,c.clamp_min(0)]),
                   ('closed_names',lambda:qq@pp.T),('closed_raw',lambda:qs@ps.T)]:
        v=fn()
        # Never mix different score scales across named/unnamed photos in the restricted evaluation.
        out[key]=t.where(valid,v,s).cpu()
        if key in ('sketch_name','photo_name'):
            out[key+'_raw']=t.where(valid,v*(tq if key=='sketch_name' else tp),s).cpu()
        del v
    del p,q
    rows,ranks={},{}
    restricted={}
    for key in list(out):
        d=out.pop(key).cuda()
        full=[measure(a,l,b,True) for a,b in zip(d.split(384),y.split(384))]
        rows[key],ranks[key]=[t.cat(items) for items in zip(*full)]
        restricted[key]=t.cat([measure(a[mask][:,keepp],l[keepp],b[mask],False)[0] for a,b,mask in zip(
             d.split(384),y.split(384),keepq.split(384)) if mask.any()])
        del d,full
        print(j,key,'checked',flush=True)
    for key in ('p376','fp'):
        a=rows[key].mean(0)[[int(j)-1,int(j)+1,4,5,11]]
        assert np.max(abs(a.numpy()-prev['metrics'][key]))<1.e-6
    whole=describe(rows,y.cpu().numpy(),j,'whole')
    known=describe(restricted,y[keepq].cpu().numpy(),j,'mapped only')
    out.clear()
    kd=replay(j,rows,ranks,l,y)
    save('label_pair',j,dict(diagnostic_only=dict(whole=whole,restricted=known),
         n=len(y),gallery=len(l),queries_known=int(keepq.sum()),photos_known=int(keepp.sum()),mapped=len(ids),
         prefer_fp_query=int(iq.sum()),prefer_fp_photo=int(ip.sum()),inputs=sha,seed=42,kd=kd,workers=9,
         bootstrap_by_class=10000,seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
