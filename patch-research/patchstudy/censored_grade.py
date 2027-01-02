"""Check every true pair score before judging the log midpoint on rankings."""
from censored_names import prepare,score,pack,unpack,compact,toy
from direct_core import features,post,labels,init,save,t,np,verified,independent,interval
from ranking_depth import measure,metrics
from template_retention import report
import multiprocessing as mp
import time


def official(k):
    it=metrics.metric_batches(zip(ranks[k],ys),ls,0 if split=='1' else 200,100 if split=='1' else 200,1)
    kd=100*t.cat(list(it)).double()
    err=float((kd-rows[k][:,[int(split)-1,int(split)+1]]).abs().max())
    assert err<.001
    return dict(n=len(ys),mean=kd.mean(0).tolist(),err=err)


def quantities(s,p,y):
    a,b=s['L'],s['U']
    delta=t.maximum(a-p,p-b)
    width=(b/a).log()
    assert delta.max()<1e-10 and width.min()>-1e-7 and a.min()>0
    pos=(p/a).log()/width.clamp_min(1e-14)
    high=p.topk(200,1).indices
    values=[width,pos,(p>s['test']).double(),(delta>1e-11).double()]
    z=t.stack([t.stack([x.mean(1),x.gather(1,high).mean(1),
                     (x*y).sum(1)/y.sum(1)],1) for x in values],2)
    return z.cpu(),delta.max()


@t.inference_mode()
def run(j,checks):
    global rows,ranks,split,ys,ls
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    file='fill_choice'+j+'.npz'
    hashes[file]=verified((file,'fill_choice_encode'))
    with np.load(file) as obj:
        aug=t.tensor(obj['views'][:,1],device=T.device)
        aug=t.where(t.tensor(obj['same'],device=T.device)[:,None],Q,aug)
    T=T.double()
    def fn(q,b):
        p=post(b.double(),T)
        val,y=p.topk(16,1)
        return score(prepare(post(q.double(),T)),y,val)['test']
    def fp16(q,b):
        return compact(prepare(post(q.double(),T)),pack(post(b.double(),T)))[0]
    direct=independent(fn,Q,B)
    compressed=independent(fp16,Q,B)
    print('independent',j,direct,compressed)
    assert max(direct['max_abs'])<1e-10 and max(compressed['max_abs'])<1e-6
    names,L,Y,pi=labels(j)
    ys,ls,split=Y.cpu(),L.cpu(),j
    y=ys.numpy()
    ranks={k:t.empty((len(Y),len(L)),dtype=t.float32) for k in ('test','packed','expected','p376','two_test','two_p376')}
    rows={}
    p=post(B.double(),T)
    val,ix=p.topk(16,1)
    code=pack(p)
    ic,vc,scale=unpack(code,len(T))
    assert t.equal(ic,ix)
    print('max count',j,float(((1-val.sum(1))/val[:,-1]).max()))
    errors=[]
    diagnostics=[]
    for i in range(0,len(Q),128):
        sl=slice(i,i+128)
        q=post(Q[sl].double(),T)
        prep=prepare(q)
        whole=q@p.T
        s=score(prep,ix,val)
        two=(q+post(aug[sl].double(),T))/2
        s['packed']=score(prep,ic,vc)['test']
        s['two_test']=score(prepare(two),ix,val)['test']
        s['two_p376']=two@p.T
        s['fp']=F[sl]@H.T
        s['p376']=whole
        for k,v in s.items():
            a,r=measure(v[:,pi],L,Y[sl],k in ranks)
            rows.setdefault(k,[]).append(a)
            if r is not None:ranks[k][sl]=r
        stats,error=quantities(s,whole,Y[sl,None]==L[pi.argsort()][None])
        diagnostics.append(stats)
        errors.append(error)
        if i%4096==0:print(j,i)
    check=dict(synthetic=checks,independent=direct,compact=compressed,
               scaled=int((scale!=1).sum()),max_excess=float(t.stack(errors).max()))
    z=report(j,names,rows,L,Y,check,hashes)
    z['ambiguity']=t.cat(diagnostics).mean(0).tolist()
    z['two']=interval((t.cat(rows['two_test'])-t.cat(rows['two_p376']))[:,int(j)-1].numpy(),y)
    z['excess']=[interval((t.cat(rows[k])-t.cat(rows['expected']))[:,int(j)-1].numpy(),y)
                  for k in ('L','U','mid','free')]
    rows={k:t.cat(v) for k,v in rows.items()}
    print('scored',j,{k:round(v[0],3) for k,v in z['metrics'].items()},z['ambiguity'])
    with mp.get_context('fork').Pool(processes=6) as pool:
        z['kd']=dict(zip(ranks,pool.map(official,list(ranks))))
    ranks.clear()
    z['workers']=6
    z['seconds']=time.monotonic()-start
    save('censored_grade',j,z)


if __name__=='__main__':
    init()
    checks=toy()
    print(checks)
    for j in '12':run(j,checks)
    print('DONE')
