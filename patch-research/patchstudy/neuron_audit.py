"""Measure one-word retrieval AP. All scores fixed before label-dependent exclusions."""
from term_specificity import *
from pathlib import Path


def group(z,words,ids,Y,tables,masks):
    w=words
    ok=w!=ids[Y,None]
    a,b=(x[Y[:,None],w] for x in tables)
    right=(a>=50)&(b>=50)
    val={}
    for key,u in z.items():
        ix=u.masked_fill(~ok,-t.inf).argmax(1,True)
        mean=(a+b)/2
        take=lambda x:x.gather(1,ix).flatten().cpu().numpy()
        valid,wins=balance(right,ok,u)
        val[key]=dict(ap=take(mean),good=take(right)*100.,valid=valid.cpu().numpy(),wins=wins.cpu().numpy())
    y=Y.cpu().numpy()
    out={}
    for k,mask in masks.items():
        use=mask.cpu().numpy()
        G=dict(n=int(use.sum()),classes=len(np.unique(y[use])),single={},stable={},vs={},pairs={})
        cl=lambda d,idx=use:interval(d[idx],y[idx]) if idx.any() else None
        for name,v in val.items():
            G['single'][name]=cl(v['ap'])
            G['stable'][name]=cl(v['good'])
            hit=use&v['valid']
            G['pairs'][name]=dict(n=int(hit.sum()),accuracy=cl(v['wins'],hit))
            if name!='routes':
                G['vs'][name]=cl(val['routes']['ap']-v['ap'])
        out[k]=G
        print(k,G['n'],{name:round(v[0],2) for name,v in G['single'].items()},flush=True)
    return out


@t.inference_mode()
def run(j):
    start=time.monotonic()
    f,h,Q,B,T,_,sha=features(j)
    prev=earlier(j,sha,'tail_capacity')
    old=earlier(j,sha,'neuron_words')
    name='neuron_words'+j+'.npz'
    with open(name,'rb') as fp:sha[name]=hashlib.file_digest(fp,'sha256').hexdigest()
    assert sha[name]==old['sha']
    T=T.double()
    p=post(B.double(),T)
    s=t.cat([post(v.double(),T)@p.T for v in Q.split(384)])
    fp=f@h.T
    first=prefix(Q,T)[:,32:].contiguous()
    with np.load(name) as data:
        z=t.tensor(data['z'],device=Q.device)
        assert np.array_equal(first.cpu().numpy(),data['ids'])
    logits=lambda vec:t.cat([((90*x.double())@T.T).gather(1,i) for x,i in zip(vec.split(384),first.split(384))])
    scores=dict(routes=z[:,0],shuffle=z[:,1],summed=z[:,2],fp=logits(f),q=logits(Q))
    assert all(t.isfinite(v).all() for v in scores.values())
    names,L,Y,pi=labels(j)
    _,files,gl,_,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert prev['partition']==info
    tables=[]
    checks=[]
    c=int(j)-1
    for sub in folds:
        v=p[sub].T
        gt=gl.cuda()[sub]
        order=t.cat([a.argsort(dim=1,descending=True,stable=True).int() for a in v.split(512)])
        u=all_ap(order,gt,len(names),c)
        checks.append(check_words(order,u,gt,c))
        tables.append(u[:,:,0].T.contiguous())
        del order,v
    def assess(x):
        return t.cat([measure(a[:,pi],L,b,False)[0] for a,b in zip(x.split(384),Y.split(384))]).cuda()
    a,d=assess(fp),assess(s)
    l=a[:,4]>0
    b=d[:,4]>0
    masks=dict(all=t.ones_like(l),both_miss=l&b,fp_only=~l&b,p376_only=l&~b,
               both_under50=(a[:,c]<50)&(d[:,c]<50),p376_under50=d[:,c]<50)
    ids,sha['evaluation_names']=tags(names,T.device)
    results=group(scores,first,ids,Y,tables,masks)
    for k,r in results.items():
        if k in prev['diagnostic_only']:
            base=prev['diagnostic_only'][k]
            assert base['n']==r['n'] and abs(r['single']['fp'][0]-base['metrics']['fp_pick'][0])<1.e-6
    print(j,results['all']['vs'],flush=True)
    save('neuron_audit',j,dict(diagnostic_only=results,inputs=sha,word_kd=checks,partition=info,seed=42,
        bootstrap_by_class=10000,device=t.cuda.get_device_name(),seconds=time.monotonic()-start,workers=10,
        peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
