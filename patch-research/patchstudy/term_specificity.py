"""Matched wrong-class list expectation, read only after all independent image scores."""
from stable_terms import *


def balance(edges,both,high):
    base=(edges[:,:-1]!=edges[:,1:])&both[:,:-1]&both[:,1:]
    before=base&edges[:,:-1]
    after=base&edges[:,1:]
    valid=before.any(1)&after.any(1)
    win=50+50*(high[:,:-1]-high[:,1:]).sign()
    first=(win*before).sum(1)/before.sum(1).clamp_min(1)
    last=((100-win)*after).sum(1)/after.sum(1).clamp_min(1)
    return valid,((first+last)/2).double()


def describe(good,first,other,ids,groups,Y):
    # nclass x nquery counts. Rows are evaluated against the target class only here.
    allowed=good.clone()
    known=t.where(ids>=0)[0]
    allowed[known,ids[known]]=False
    cnt=t.stack([col[first].sum(1) for col in allowed])
    idx=t.arange(len(Y),device=first.device)
    actual=cnt[Y,idx]
    mask=first!=ids[Y,None]
    right=allowed[Y[:,None],first]
    ok,win=balance(right,mask,other)
    out={}
    for key,sub in groups.items():
        i=t.where(sub)[0]
        k=Y[i]
        assert len(k)>0
        # All donors in the same failure stratum from a different class. No random tie selection.
        classes=t.arange(len(allowed),device=k.device)
        wrong=classes[:,None]!=k
        counts=wrong.sum(1).clamp_min(1)
        assert (counts[k]<(len(k))).all() and len(k.unique())>1
        z=cnt[:,i]
        alt=((z*wrong).sum(1)/counts)[k]
        any_alt=(((z>0)*wrong).sum(1)/counts)[k]*100
        same=actual[i].double()
        has=100.*(same>0)
        labels=k.cpu().numpy()
        report=lambda x:interval(x.double().cpu().numpy(),labels)
        sel=ok[i]
        out[key]=dict(n=len(k),classes=int(k.unique().numel()),count=report(same),wrong=report(alt),delta=report(same-alt),
            coverage=report(has),wrong_coverage=report(any_alt),delta_coverage=report(has-any_alt),
            valid=int(sel.sum()),fp_wins=interval(win[i[sel]].cpu().numpy(),labels[sel.cpu().numpy()]) if sel.any() else None)
    return out


@t.inference_mode()
def run(j):
    start=time.monotonic()
    f,h,Q,B,T,_,sha=features(j)
    old=earlier(j,sha,'stable_terms')
    assert all(sha[k]==old['inputs'][k] for k in list(sha)[:-1])
    T=T.double()
    p=post(B.double(),T)
    s=t.cat([post(v.double(),T)@p.T for v in Q.split(384)])
    fp=f@h.T
    first=prefix(Q,T)[:,32:].contiguous()
    other=t.cat([((90*x.double())@T.T).gather(1,i) for x,i in zip(f.split(384),first.split(384))])
    names,L,Y,pi=labels(j)
    _,files,gl,_,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert old['partition']==info
    tables=[]
    checks=[]
    for sub in folds:
        v=p[sub].T
        gt=gl.cuda()[sub]
        order=t.cat([a.argsort(dim=1,descending=True,stable=True).int() for a in v.split(512)])
        table=[]
        for c in [0,1]:
            u=all_ap(order,gt,len(names),c)
            checks.append(check_words(order,u,gt,c))
            table.append(u[:,:,0].T)
        tables.append(t.stack(table+[u[:,:,1].T]))
        print(j,'validated',checks[-1],flush=True)
        del v,order
    def assess(x):
        return t.cat([measure(a[:,pi],L,b,False)[0] for a,b in zip(x.split(384),Y.split(384))]).cuda()
    a,d=assess(fp),assess(s)
    c=int(j)-1
    l=a[:,4]>0
    b=d[:,4]>0
    groups=dict(all=t.ones_like(l),both_miss=l&b,fp_only=~l&b,p376_only=l&~b,
                both_under50=(a[:,c]<50)&(d[:,c]<50),p376_under50=d[:,c]<50)
    ids,sha['evaluation_names']=tags(names,T.device)
    results={}
    for i,k in enumerate(('all','200','p200')):
        good=(tables[0][i]>=50)&(tables[1][i]>=50)
        x=describe(good,first,other,ids,groups,Y)
        if c==i:
            for key,r in x.items():
                prev=old['diagnostic_only'][key]
                assert r['n']==prev['n'] and abs(r['count'][0]-prev['values']['tail_count'][0])<1.e-7
        results[k]=x
        print(j,k,[(key,round(r['count'][0],2),round(r['wrong'][0],2),round(r['fp_wins'][0],2) if r['valid'] else None) for key,r in x.items()],flush=True)
    save('term_specificity',j,dict(diagnostic_only=results,inputs=sha,partition=info,word_kd=checks,seed=42,workers=10,
        bootstrap_by_class=10000,device=t.cuda.get_device_name(),seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
