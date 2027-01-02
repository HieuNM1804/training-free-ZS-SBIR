"""The FP and P376 controls share one set of independent descriptors per original image."""
from direct_core import features,post,labels,init,save,t,np,verified,interval
from direct_ablation import grade,earlier,record,deltas,main
from ce_readouts import encode
from fp_reflect_encode import tokens,Images,paths
import time


def views(m,ds,ids,sketch):
    z=Images([ds[i] for i in ids])
    raw=t.stack([z[i] for i in range(len(z))]).cuda()
    x=(raw.permute(0,3,1,2).contiguous().float()/255-m.mu)/m.sd
    f,q,b,_=encode(m.v,x)
    if sketch:
        u=tokens(m,raw)
        assert (f-u[:,0]).abs().max()<2.e-5
        return f,q,u[:,1:]
    return f,b


def shots(j,m,score,s,T,n=8):
    _,g,_,q,_=paths('sketchy_'+j)
    keys=list(s)
    def calc(a,b):
        f,Q,v=views(m,q,a,True)
        h,B=views(m,g,b,False)
        r=score(f,Q,v,h,B,T)
        return t.stack([r[k].double() for k in keys],1)
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=t.stack([v[iq].double() for v in s.values()],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    a=t.stack([calc([u],[v])[0,:,0] for u,v in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    pairs=[(a,b.diagonal(dim1=0,dim2=2).T),(b,ref[:,:,ig]),(b,c[:n,:,k:k+n].flip([0,2])),
           (b,c[:n,:,k+n:].flip(0)),(b[:3],c[n:,:,k+n:]),(b,d[:,:,k:]),(d,ref[:,:,high+ig]),
           (b,e[n:]),(b,e[:n].flip(0))]
    def maxima(ls):
        return t.stack([v.abs().amax(0) if v.ndim==2 else v.abs().amax((0,2)) for v in ls]).amax(0)
    err=maxima([x-y for x,y in pairs])
    scale=maxima([(x-y)/y.abs().clamp_min(1.e-8) for x,y in pairs])
    print('check',dict(zip(keys,err.tolist())),flush=True)
    assert float(err.max())<2.e-4
    return dict(max_abs=dict(zip(keys,err.tolist())),max_relative=dict(zip(keys,scale.tolist())),
        higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist(),pairs=n,tol=2.e-4)


def summarize(tag,j,sha,ck,prev,s,main_key,start,**extra):
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    s.clear()
    for k in ('fp','p376'):
        err=abs(np.subtract(metrics[k],prev['metrics'][k])).max()
        assert err<1.e-6,(k,err,metrics[k],prev['metrics'][k])
    y=Y.cpu().numpy()
    b=maps['p376']
    u=maps[main_key]
    vs={k:deltas(a-b,y) for k,a in maps.items() if k!='p376'}
    ctrl={k:deltas(u-a,y) for k,a in maps.items() if k!=main_key}
    oracle=interval(np.maximum(u[:,0]-b[:,0],0),y)
    hits={}
    for k in ('fp','p376'):
        z=maps[k][:,2]>0
        hits[k]=dict(missed=int(z.sum()),rescued=int((z&(u[:,2]==0)).sum()),
                     lost=int((~z&(u[:,2]>0)).sum()))
    both=(maps['fp'][:,2]>0)&(b[:,2]>0)
    hits['both']=dict(missed=int(both.sum()),rescued=int((both&(u[:,2]==0)).sum()))
    print(j,'delta',vs[main_key][0],'oracle',oracle,hits,flush=True)
    record(tag,j,sha,ck,metrics,rows,ranks,L,Y,start,main_key=main_key,vs_p376=vs,vs_control=ctrl,
           oracle_delta_p376_or_main=oracle,hits=hits,bootstrap_by_class=10000,**extra)
