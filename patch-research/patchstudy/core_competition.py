"""Full factorial on word support and normalization. Label names only after ranking."""
from direct_core import features,labels,post,evaluate,init,save,t,np,interval,independent
from lexical_variants import IDBITS,base64,json,Path,hashlib,SHA
from second_order import compare


def core(device):
    raw=Path('things_ids.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA
    ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8)))
    pool={x[5] for x in json.loads(raw)['tokens'] if len(x)==8}
    mask=t.tensor(np.isin(ids,list(pool)),device=device)
    assert int(mask.sum())==1363
    return ids,mask


def scores(q,c,d):
    a,b=q
    pc,pd=c.sum(1),d.sum(1)
    u=a@c.T
    v=b@d.T
    return dict(p376=u+v,cut=u,divide=(u+v)/pc,common=u/pc,full=u/pc/a.sum(1,keepdim=True),
                tail=v,tail_divide=v/pd)


def describe(a,y,mask):
    if not mask.any():return {}
    yy=y[mask]
    z={k:v[mask] for k,v in a.items()}
    diff=(z['common']-z['p376'])[:,0]
    order=(z['cut']-z['p376']+z['common']-z['divide'])[:,0]/2
    return dict(n=int(mask.sum()),classes=len(np.unique(yy)),
            map={k:float(v[:,0].mean()) for k,v in z.items()},
            effects={k:interval(v,yy) for k,v in dict(cut=order,divide=diff-order,total=diff,
                cut_first=(z['cut']-z['p376'])[:,0],divide_last=(z['common']-z['cut'])[:,0],
                divide_first=(z['divide']-z['p376'])[:,0]).items()})


def evaluator(j,Q,B,T,mask,ids,rows):
    names,L,Y,pi=labels(j)
    y=Y.cpu().numpy()
    l=L[pi.argsort()].cpu().numpy()
    ref=json.loads(Path(__file__).with_name('label_ids_eval.json').read_bytes())
    lookup={int(k):i for i,k in enumerate(ids)}
    source=np.array([lookup.get(ref[k],-1) for k in names])
    m=mask.cpu().numpy()
    tag=np.where(source<0,'absent',np.where(m[source],'C','D'))
    base=m.mean()
    def masses(x,labels):
        out=[]
        for i in range(0,len(x),512):
            sl=slice(i,i+512)
            p=post(x[sl].double(),T)
            use=t.tensor(source[labels[sl]],device=T.device)
            own=p.gather(1,use.clamp(min=0)[:,None]).flatten()*(use>=0)
            r=p[:,mask].sum(1)
            rest=(r-own*mask[use])/(1-own)
            out.append(t.stack([r,rest,own],1).cpu())
        z=t.cat(out).numpy()
        assert np.isfinite(z).all() and (z[:,:2]>=-1e-8).all() and (z[:,:2]<=1+1e-8).all()
        return z
    q=masses(Q,y)
    p=masses(B,l)
    info={}
    for i,name in enumerate(names):
        qs=q[y==i]
        ps=p[l==i]
        info[name]=dict(tag=tag[i],q=np.median(qs,0).tolist(),p=np.median(ps,0).tolist(),
            rate_q=(qs[:,:2]>base).mean(0).tolist(),rate_p=(ps[:,:2]>base).mean(0).tolist(),
            map={k:float(v[y==i,0].mean()) for k,v in rows.items()})
    by={}
    for k in ['C','D','absent','all']:
        pick=(tag[y]==k) if k!='all' else y>=0
        z=describe(rows,y,pick)
        if not z:continue
        for key,w,lab in [('sketch',q,y),('photo',p,l)]:
            x=w[tag[lab]==k] if k!='all' else w
            z[key]=dict(median=np.median(x,0).tolist(),high=(x[:,:2]>base).mean(0).tolist())
        by[k]=z
    agreement={}
    for i,k in enumerate(('mass','remove_name')):
        a=q[:,i]>base
        b=p[:,i]>base
        r=np.bincount(l,weights=b)/np.bincount(l)
        other=(b.sum()-np.bincount(l,weights=b))/(len(b)-np.bincount(l))
        same=np.where(a,r[y],1-r[y])*100
        neg=np.where(a,other[y],1-other[y])*100
        agreement[k]=[float(same.mean()),float(neg.mean()),interval(same-neg,y)]
    return dict(by_class=info,by_group=by,agreement=agreement,base=float(base))


@t.inference_mode()
def run(j):
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    ids,mask=core(T.device)
    def project(x):
        p=post(x.double(),T)
        return p[:,mask],p[:,~mask]
    check=independent(lambda q,b:scores(project(q),*project(b))['common'],Q,B)
    assert max(check['max_abs'])<1e-8
    c,d=project(B)
    names,L,Y,pi=labels(j)
    rows={}
    order=0
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        z=scores(project(Q[sl]),c,d)
        z.update(fp=F[sl]@H.T)
        for k,s in z.items():
            rows.setdefault(k,[]).append(evaluate(s[:,pi],L,Y[sl],j).cpu())
        ranks=[z[k][:,pi].argsort(dim=1,descending=True,stable=True) for k in ['common','full']]
        order+=(ranks[0]!=ranks[1]).sum().item()
    a={k:t.cat(v).double().numpy() for k,v in rows.items()}
    a['oracle']=np.where(a['common'][:,0:1]>a['p376'][:,0:1],a['common'],a['p376'])
    out=compare(a,Y.cpu().numpy(),'common')
    out.update(evaluator(j,Q,B,T,mask,ids,a))
    out.update(check=check,order=order,inputs=hashes,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    print(j,{k:round(z[0],3) for k,z in out['metrics'].items()})
    print(j,{k:[v['classes'],v['effects']['total'][0]] for k,v in out['by_group'].items()},out['agreement'])
    save('core_competition',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
