"""Exhaustive attribution of fixed ranking losses. Names enter only after scoring."""
from direct_core import features,post,labels,init,save,t,np,verified,interval
from ranking_depth import measure
from template_retention_bank import words
from direct_verify import replay
import json,time,hashlib
from pathlib import Path

BITS=[format(i,'03b') for i in range(8)]+['unmapped','tie','empty']


def tags(names,device):
    fn=Path(__file__).with_name('label_ids_eval.json')
    mapping=json.loads(fn.read_bytes())
    lut={int(x):i for i,x in enumerate(words())}
    return t.tensor([lut.get(mapping[k],-1) for k in names],device=device),hashlib.sha256(fn.read_bytes()).hexdigest()


def explicit(order,y,L,q,p,ids):
    c=L[order]
    pos=t.where(c==y)[0]
    losses=t.zeros(11,device=ids.device,dtype=t.double)
    if not len(pos):
        losses[10]=100
        return losses
    for sl in pos.split(64):
        # For every positive, enumerate each preceding negative.
        ii,kk=t.where((t.arange(len(order),device=ids.device)[None]<sl[:,None])&(c[None]!=y))
        a=order[sl[ii]]
        b=order[kk]
        z=c[kk]
        s=q[y]-q[z]
        u=p[a,y]-p[a,z]
        v=p[b,z]-p[b,y]
        g=4*(s>0).long()+2*(u>0).long()+(v>0).long()
        g=t.where((s==0)|(u==0)|(v==0),9,g)
        g=t.where((ids[y]<0)|(ids[z]<0),8,g)
        losses+=t.bincount(g,weights=100./(len(pos)*(sl[ii].double()+1)),minlength=11)
    return losses


def allocate(order,Y,L,q,p,ids,verify=False):
    n,k=order.shape
    cls=L[order]
    r=t.arange(n,device=Y.device)
    positive=cls==Y[:,None]
    h=positive.sum(1)
    i,j=t.where(positive)
    # For positive j, compare its evidence for y against each alternative class.
    alt=t.arange(len(ids),device=Y.device)
    S=(q[r,Y,None]-q)[i]
    P=p[order[i,j]]
    P=P[t.arange(len(i),device=Y.device),Y[i],None]-P
    missing=(ids[Y[i],None]<0)|(ids[None,:]<0)
    N=p[order,cls]-p[order,Y[:,None]]
    base=4*(S>0).long()+2*(P>0).long()
    parts=t.zeros(n,11,device=Y.device,dtype=t.double)
    factor=100./((j.double()+1)*h[i])
    for state,match in enumerate((N<0,N>0,(N==0)&~positive)):
        # Positive photos have N=0 and are excluded from all three counts.
        st=(cls[:,:,None]==alt[None,None,:])&match[:,:,None]
        cnt=st.cumsum(1,dtype=t.int32)[i,j]
        bins=t.where((S==0)|(P==0)|(state==2),9,base+state)
        bins=t.where(missing,8,bins)
        add=t.zeros(len(i),11,dtype=t.double,device=Y.device)
        add.scatter_add_(1,bins,cnt.double()*factor[:,None])
        parts.index_add_(0,i,add)
    parts[h==0,10]=100
    err=0.
    if verify:
        for u in (0,n//2,n-1):
            err=max(err,float((parts[u]-explicit(order[u],Y[u],L,q[u],p,ids)).abs().max()))
        assert err<1e-7,err
    return parts,err


def describe(data,y):
    out={}
    for k,x in data.items():
        d={key:x[:,i] for i,key in enumerate(BITS)}
        d['photo_error']=x[:,[0,1,2,4,5,6]].sum(1)
        d['known']=x[:,:8].sum(1)
        d['sketch_error']=x[:,:4].sum(1)
        d['positive_error']=x[:,[0,1,4,5]].sum(1)
        d['negative_error']=x[:,[0,2,4,6]].sum(1)
        d['sketch_only_minus_perfect']=d['011']-d['111']
        d['sketch_only_minus_photo']=d['011']-d['photo_error']
        d['all']=x.sum(1)
        out[k]=dict(loss={a:interval(z,y) for a,z in d.items()},
                    share={a:float(100*z.mean()/d['all'].mean()) for a,z in d.items()})
    changes={}
    for k in ['two','two_fixed','fp']:
        delta=data[k]-data['p376']
        changes[k]={a:interval(delta[:,i],y) for i,a in enumerate(BITS)}
    return dict(methods=out,change=changes)


@t.inference_mode()
def run(j):
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    names,L,Y,pi=labels(j)
    keys=('fp','p376','two')
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in keys}
    rows={k:[] for k in keys}
    # Complete all retrieval rankings and freeze them before reading any name mapping.
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        q=post(Q[sl].double(),T)
        m=(q+post(Z[sl].double(),T))/2
        for key,s in zip(keys,[F[sl]@H.T,q@P.T,m@P.T]):
            a,h=measure(s[:,pi],L,Y[sl],True)
            rows[key].append(a)
            ranks[key][sl]=h
    print(j,'fixed ranks')
    ids,sha=tags(names,T.device)
    hashes['evaluation_label_ids']=sha
    p=P[:,ids.clamp_min(0)][pi]
    qs=t.cat([post(batch.double(),T)[:,ids.clamp_min(0)] for batch in Q.split(384)])
    zs=t.cat([post(batch.double(),T)[:,ids.clamp_min(0)] for batch in Z.split(384)])
    amounts={k:{'all':[],'200':[]} for k in (*keys,'two_fixed')}
    check={'explicit':0.,'total':0.}
    rows={k:t.cat(z) for k,z in rows.items()}
    for i in range(0,len(Q),192):
        sl=slice(i,i+192)
        for key in keys:
            order=ranks[key][sl].cuda().argsort(dim=1,descending=True)
            for tag in ([key,'two_fixed'] if key=='two' else [key]):
                q=(qs[sl]+zs[sl])/2 if tag=='two' else qs[sl]
                for z,(depth,w) in enumerate([('all',order),('200',order[:,:200])]):
                    a,e=allocate(w,Y[sl],L,q,p,ids,verify=(i==0))
                    a=a.cpu()
                    check['explicit']=max(e,check['explicit'])
                    err=float((a.sum(1)+rows[key][sl,z]-100).abs().max())
                    check['total']=max(err,check['total'])
                    assert err<1.e-7,err
                    amounts[tag][depth].append(a)
        if i%3840==0:print(j,i,check,round(time.monotonic()-start,1))
    y=Y.cpu().numpy()
    result=dict(check=check,inputs=hashes,n=len(Y),gallery=len(L),known_names=int((ids>=0).sum()),
                metrics={k:a.mean(0)[[int(j)-1,int(j)+1,4,5,11]].tolist() for k,a in rows.items()},
                peak=t.cuda.max_memory_allocated(),device=t.cuda.get_device_name())
    for depth in ('all','200'):
        data={k:t.cat(x[depth]).numpy() for k,x in amounts.items()}
        result[depth]=describe(data,y)
        result[depth]['per_class']={name:{k:x[y==c].mean(0).tolist() for k,x in data.items()}
                                    for c,name in enumerate(names)}
        print(j,depth,[(k,x.mean(0).round(2).tolist()) for k,x in data.items()])
    result['kd']=replay(j,rows,ranks,L,Y)
    result.update(workers=len(ranks),seconds=time.monotonic()-start)
    save('error_triad',j,result)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
