"""Exact expected single-word AP, distinct from the AP of marginal scores."""
import time,json
from pathlib import Path
from direct_core import features,post,labels,init,save,t,np,verified,interval
from direct_verify import replay
from template_retention import report
from template_retention_bank import words
from error_triad import tags
from ranking_depth import measure,metrics
from name_removal import laws


def all_ap(order,L,nclass,col):
    # Stable regrouping of the sorted list by class gives the hit number in each class.
    n,g=order.shape
    k=200 if col else g
    p=200 if col else 100
    scores=[]
    for z in order.split(512):
        h=L[z[:,:k].long()]
        loc=h.argsort(dim=1,stable=True)
        lab=h.gather(1,loc)
        size=t.zeros(len(z),nclass,device=L.device,dtype=t.long).scatter_add_(1,h,t.ones_like(h))
        top=t.zeros_like(size).scatter_add_(1,h[:,:p],t.ones_like(h[:,:p]))
        end=size.cumsum(1)
        before=end-size
        hit=t.arange(1,k+1,device=L.device)[None]-before.gather(1,lab)
        assert (hit>=1).all()
        part=(hit.double()/(loc+1)).cumsum(1)
        part=t.nn.functional.pad(part,(1,0))
        ap=(part.gather(1,end)-part.gather(1,before))/size.clamp_min(1)
        scores.append(t.stack([ap,top.double()/p],2)*100)
    return t.cat(scores)


def check_words(order,summary,L,col):
    select=t.linspace(0,len(order)-1,64,device=L.device).long()
    sub=order[select].long()
    g=len(L)
    ranks=t.empty_like(sub,dtype=t.float32).scatter_(1,sub,t.arange(1,g+1,device=L.device,dtype=t.float32).expand_as(sub))
    s=(1-ranks/(g+1)).cpu()
    n=summary.size(1)
    pairs=((row,i) for row in s for i in t.arange(n))
    kd=100*t.cat(list(metrics.metric_batches(pairs,L.cpu(),200 if col else 0,200 if col else 100,8))).double()
    ref=summary[select].reshape(-1,2).cpu()
    err=float((kd-ref).abs().max())
    assert err<.001
    return dict(n=len(kd),zero=int((ref[:,0]==0).sum()),err=err)


def describe(a,y):
    return {k:interval(z,y) for k,z in a.items()}


def evidence(j,names,Y,rows,ids,ap,features,T):
    col=int(j)-1
    y=Y.cpu().numpy()
    parts={}
    expected={}
    total=t.zeros(len(names),len(T),device=T.device,dtype=t.double)
    lookup=words()
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        w=[x[sl] for x in features]
        q=laws(*w,T)
        f=ap[:,Y[sl]].T
        for k,v in q.items():
            expected.setdefault(k,[]).append((v*f).sum(1))
        first=q['p376']
        d=q['test']-first
        pos=d.clamp_min(0)
        neg=(-d).clamp_min(0)
        assert (pos.sum(1)-neg.sum(1)).abs().max()<1e-10
        head=first>=first.topk(32,1).values[:,-1:]
        assert (head.sum(1)==32).all()
        some=head.clone()
        for x in w[1:]:
            z=post(x.double(),T)
            top=z>=z.topk(32,1).values[:,-1:]
            assert (top.sum(1)==32).all()
            some|=top
        exact=t.arange(len(T),device=T.device)[None]==ids[Y[sl],None]
        masks={'whole':t.ones_like(head),'exact':exact,'start':head,'late':some&~head,
               'none':~some,'late_other':some&~head&~exact,'none_other':~some&~exact,'start_other':head&~exact}
        for k,m in masks.items():
            vals=t.stack([(pos*m).sum(1),(neg*m).sum(1),(pos*f*m).sum(1),(neg*f*m).sum(1)],1)
            parts.setdefault(k,[]).append(vals)
        total.index_add_(0,Y[sl],d*f)
    a={k:t.cat(z).cpu().numpy() for k,z in expected.items()}
    p={k:t.cat(z).cpu().numpy() for k,z in parts.items()}
    assert np.max(abs(p['start']+p['late']+p['none']-p['whole']))<1.e-9
    assert np.max(abs(p['start_other']+p['late_other']+p['none_other']+p['exact']-p['whole']))<1.e-9
    assert np.max(abs(p['whole'][:,2]-p['whole'][:,3]-(a['test']-a['p376'])))<1.e-8
    act={k:rows[k][:,col].numpy() for k in a}
    out={}
    for k,v in a.items():
        delta=act[k]-act['p376']
        change=v-a['p376']
        out[k]=describe(dict(single=v,pooled=act[k],excess=act[k]-v,gain=delta,delta_single=change,
                   delta_excess=delta-change,contrast=2*change-delta),y)
        out[k]['wins']=int((np.bincount(y,weights=change)>0).sum())
    stats={}
    for k,v in p.items():
        up,dn,better,worse=v.T
        stats[k]=describe(dict(up=up,down=dn,pos=better,neg=worse,net=better-worse),y)
        stats[k]['receiving']=float(better.mean()/up.mean()) if up.mean() else None
        stats[k]['donating']=float(worse.mean()/dn.mean()) if dn.mean() else None
    top={}
    for i,name in enumerate(names):
        sl=y==i
        v=(total[i]/sl.sum()).cpu().numpy()
        target=float((a['test']-a['p376'])[sl].mean())
        assert abs(v.sum()-target)<1e-8
        def best(z):
            return [[int(lookup[b]),float(v[b]),float(ap[b,i])] for b in z]
        idx=np.argsort(v,kind='stable')
        top[name]=dict(n=int(sl.sum()),pooled=float((act['test']-act['p376'])[sl].mean()),single=target,
             positive=best(idx[-5:][::-1]),negative=best(idx[:5]))
    return dict(level=out,parts=stats,words=top)


@t.inference_mode()
def run(j):
    start=time.monotonic()
    F,H,Q,B,T,V,sha=features(j)
    T=T.double()
    P=post(B.double(),T)
    src='name_removal_'+j+'.json'
    sha[src]=verified((src,'name_removal'))
    prev=json.loads(Path(src).read_bytes())
    for file,tag in [('mirror'+j+'.npy','mirror_encode'),('light'+j+'.npz','shared_light_encode')]:
        sha[file]=verified((file,tag))
        assert sha[file]==prev['inputs'][file]
    M=t.tensor(np.load('mirror'+j+'.npy')[:,1],device=T.device)
    with np.load('light'+j+'.npz') as z:
        blank=z['info'][:,0]==0
        Z,W=t.tensor(z['q'][:,12:],device=T.device).unbind(1)
    Z[blank],W[blank]=Q[blank],M[blank]
    feats=[Q,M,Z,W]
    names,L,Y,pi=labels(j)
    col=int(j)-1
    rows,ranks={},{}
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        d={k:q@P.T for k,q in laws(*[x[sl] for x in feats],T).items()}
        d['fp']=F[sl]@H.T
        for k,s in d.items():
            a,r=measure(s[:,pi],L,Y[sl],True)
            if k not in ranks:ranks[k]=t.empty(len(Q),len(P),dtype=t.float32)
            rows.setdefault(k,[]).append(a)
            ranks[k][sl]=r
    order=t.empty(len(T),len(P),dtype=t.int32,device=T.device)
    for i in range(0,len(T),512):
        sl=slice(i,i+512)
        order[sl]=P.T[sl][:,pi].argsort(dim=1,descending=True,stable=True)
    print(j,'all word orders frozen',len(order),round(time.monotonic()-start,2))
    out=report(j,names,rows,L,Y,dict(reused_pixel_test=prev['check']),sha)
    assert all(np.allclose(v,prev['metrics'][k],atol=1e-7,rtol=0) for k,v in out['metrics'].items())
    rows={k:t.cat(r) for k,r in rows.items()}
    table=all_ap(order,L,len(names),col)
    out['word_kd']=check_words(order,table,L,col)
    print(j,'word metrics',out['word_kd'])
    del order
    ids,sha['mapping']=tags(names,T.device)
    out.update(evidence(j,names,Y,rows,ids,table[:,:,0],feats,T))
    print(j,'gain',out['level']['test'])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(seconds=time.monotonic()-start,workers=5,word_workers=8,peak=t.cuda.max_memory_allocated())
    save('word_lottery',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
