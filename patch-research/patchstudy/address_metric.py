"""Replay KD-SBIR at fixed tie order. Labels first enter after lookup."""
from table_intervention import controls,fit,projection,paths,post,load_words,init,save,t,np,interval
from tf_sbir import metrics
from concurrent.futures import ThreadPoolExecutor
import time


def rank_values(order,lab,y):
    out=[]
    for i in range(0,len(y),384):
        sl=slice(i,i+384)
        hit=(lab[order[sl]]==y[sl,None]).double()
        v=hit.cumsum(1)
        u=hit*v/t.arange(1,len(lab)+1,device=y.device)
        h=v[:,199]
        num=u[:,:200].sum(1)
        out.append(t.stack([u.sum(1)/v[:,-1],v[:,99]/100,
               num/h.clamp_min(1),h/200,num/v[:,-1].clamp_max(200),h/100,v[:,-1]/100,(h==0).double()],1)*100)
    return t.cat(out).cpu()


def replay(j,S,code,a,y,L,perm):
    order=S.T[:,code[perm]].argsort(dim=1,descending=True,stable=True)
    key,idx=t.stack([a,y],1).unique(dim=0,return_inverse=True)
    q,yy=key.T
    ref=rank_values(order[q],L[perm],yy)
    r=(1.-(order.argsort(dim=1).float()+1)/(len(L)+1)).cpu()
    assert (r.sort(1).values.diff(dim=1)>0).all()
    lab=L[perm].cpu()
    batches=metrics.metric_batches(zip(r[q.cpu()],yy.cpu()),lab,None if j=='1' else 200,100 if j=='1' else 200,10)
    result=100*t.cat(list(batches)).double()
    err=float((result-ref[:,[0,1] if j=='1' else [2,3]]).abs().max())
    assert err<1e-3
    return ref[idx.cpu()],dict(pairs=len(q),error=err,kd=result[idx.cpu()].mean(0).tolist())


def diff(a,b,y):
    d=(a-b).numpy()
    return dict(changes=[interval(d[:,k],y) for k in [2,3,4,0]],
           more_correct_lower_ap=int(((d[:,5]>1e-8)&(d[:,2]<-1e-8)).sum()),
           fewer_correct_higher_ap=int(((d[:,5]<-1e-8)&(d[:,2]>1e-8)).sum()),
           more=int((d[:,5]>1e-8).sum()),less=int((d[:,5]<-1e-8).sum()))


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B0,T=load_words(j)
    U,u,n,B,p=fit(G,T)
    code=p[:,u].argmax(1).byte().long()
    q=post(A.double(),U)
    a=(q*projection(B,n).diag()).argmax(1)
    bank,_=controls(B,n,u,p,G,U)
    _,_,gl,_,Y=paths('sketchy_'+j)
    L,y=gl.cuda(),Y.cuda()
    perm=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device)
    z=post(B0,T)
    rows={}
    check={}
    for k in ['true','mix42','identity','groups','top16']:
        rows[k],check[k]=replay(j,bank[k],code,a,y,L,perm)
        print(j,k,check[k])
    for k in ('fp','p376'):
        a=[]
        for i in range(0,len(Y),384):
            sl=slice(i,i+384)
            d=V[sl,0].cuda()@m.G.T if k=='fp' else post(Q[sl],T)@z.T
            a.append(rank_values(d[:,perm].argsort(dim=1,descending=True,stable=True),L[perm],y[sl]))
        rows[k]=t.cat(a)
    out=dict(checked=check,metrics={k:v.mean(0).tolist() for k,v in rows.items()},
         changes={k:diff(rows['true'],v,Y) for k,v in rows.items() if k!='true'},
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),workers=10)
    print(j,{k:[round(a,2) for a in v] for k,v in out['metrics'].items()})
    save('address_metric',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
