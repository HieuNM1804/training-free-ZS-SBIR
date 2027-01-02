"""Post-hoc rank exchange only. Never pass annotations to a retrieval function."""
from pathlib import Path
import time,json,hashlib
from matched_grade import family,photo_codes,verify,cv2,load
from direct_core import t,np,init,save,features,verified,labels,interval,post
from ranking_depth import measure
from direct_verify import replay
from error_triad import tags

K=32
TAGS=('raw','four')


def slices(n,b=384):
    for a in range(0,n,b):yield slice(a,min(a+b,n))


def prefix(x):
    v,i=x.topk(K+1,dim=1)
    assert (v[:,K]>0).all() and (v[:,K-1]>v[:,K]).all() and (v[:,0]>v[:,1]).all()
    return i[:,:K].contiguous()


def freeze(j,v):
    _,H,_,B,T,_,sha=features(j)
    T=T.double()
    n='matched'+j+'.npy'
    sha[n]=verified((n,'matched_encode'))
    u=t.tensor(np.load(n),device=T.device)
    p=post(B.double(),T)
    ck=verify(j,v,u,H,p,T,photo_codes(p))
    print(j,'pixel',max(ck['max_abs'].values()),flush=True)
    q={k:p.new_empty(len(u),len(T)) for k in TAGS}
    s={k:p.new_empty(len(u),len(p)) for k in TAGS}
    for z in slices(len(u)):
        _,d=family(u[z],T)
        for k in TAGS:
            q[k][z]=d[k]
            s[k][z]=d[k]@p.T
    top={k:prefix(a) for k,a in dict(q,photo=p).items()}
    ck['rank_inputs']={k:hashlib.sha256(a.cpu().numpy()).hexdigest() for k,a in top.items()}
    ck['score_hash']={k:hashlib.sha256(a.cpu().numpy()).hexdigest() for k,a in s.items()}
    print(j,'unlabeled scores locked',ck['score_hash'],flush=True)
    return p,q,top,s,sha,ck


def classify(head,ids):
    loc=(head==ids[:,None])
    has=loc.any(1)
    groups=dict(absent=ids<0,first=loc[:,0],inside=has&~loc[:,0],outside=(ids>=0)&~has)
    assert (sum(v.int() for v in groups.values())==1).all()
    return has,groups


def swap(x,head,ids):
    a=t.arange(len(x),device=x.device)
    z=x.clone()
    i=head[:,0]
    b=t.where(ids>=0,ids,i)
    z[a,b]=x[a,i]
    z[a,i]=x[a,b]
    assert t.equal(z[a,b],x[a,i]) and t.equal(z[a,i],x[a,b])
    assert float((z.sum(1)-x.sum(1)).abs().max())<1.e-12
    return z


def audit_block(q,qs,hq,iq,has,p,ps,hp,ing,base,full):
    # q, p and both prefixes were fixed before loading labels.
    ss=qs@p.T
    out={'base':base,'S':t.where(has[:,None],ss,base)}
    pp=q@ps.T
    sp=qs@ps.T
    out['P']=t.where(ing[None,:],pp,base)
    out['SP']=t.where(ing[None,:],t.where(has[:,None],sp,pp),out['S'])
    in_photo=(iq[:,None]>=0)&(p[:,iq.clamp_min(0)].T>=p.gather(1,hp[:,-1:]).T)
    out['X']=t.where(in_photo,ss,base)
    out['X_out']=t.where(in_photo&~has[:,None],ss,base)
    if full:out.update(S_all=ss,P_all=pp,SP_all=sp)
    return out


def spot(q,p,hq,hp,iq,ip,full):
    # Compare all combinations to a literal pair, including reordered and repeated others.
    def calc(a,b):
        qa,pa=q[a],p[b]
        h,g=hq[a],hp[b]
        u,v=iq[a],ip[b]
        return audit_block(qa,swap(qa,h,u),h,u,classify(h,u)[0],pa,swap(pa,g,v),
                       g,classify(g,v)[0],qa@pa.T,full)
    def cases(ix,y):
        ids=[]
        for mask in classify(ix,y)[1].values():
            ids+=t.where(mask)[0][:5].tolist()
        return ids
    a,b=cases(hq,iq),cases(hp,ip)
    b+=((p[:,iq[a].clamp_min(0)]).argmax(0)).tolist()
    z=calc(a,b)
    w=calc(a[::-1]+a[:3],b+b[::-1])
    for k in z:
        assert float((w[k][:len(a),:len(b)].flip(0)-z[k]).abs().max())<1.e-12
    def move(x,i):
        y=x.clone()
        r=int(y.argmax())
        if i>=0:y[i],y[r]=x[r],x[i]
        return y
    maxdiff=[]
    count=0
    for i,r in enumerate(a):
        x=q[r]
        u=int(iq[r])
        xs=move(x,u)
        s=u in hq[r].tolist()
        for l,c in enumerate(b):
            y=p[c]
            v=int(ip[c])
            yp=move(y,v)
            ok=v in hp[c].tolist()
            h=u in hp[c].tolist()
            count+=int(h and not s)
            xx=xs if s else x
            yy=yp if ok else y
            ref=dict(base=x@y,S=xx@y,P=x@yy,SP=xx@yy,X=(xs if h else x)@y,
                     X_out=(xs if h and not s else x)@y)
            if full:ref.update(S_all=xs@y,P_all=x@yp,SP_all=xs@yp)
            maxdiff.extend([(ref[k]-z[k][i,l]).abs() for k in ref])
    err=float(t.stack(maxdiff).max())
    assert err<1.e-12
    return dict(literal_err=err,pairs=len(a)*len(b),x_out_pairs=count)


def summarize(j,rows,names,Y,gq):
    y=Y.cpu().numpy()
    v={k:z[:,[int(j)-1,int(j)+1,4,5,11]].numpy() for k,z in rows.items()}
    agg={k:a.mean(0).tolist() for k,a in v.items()}
    raw=v['raw_base']
    out={}
    for tag in TAGS:
        a={k.split('_',1)[1]:z[:,0] for k,z in v.items() if k.startswith(tag+'_')}
        u=a['base']
        d={k:w-u for k,w in a.items() if k!='base'}
        extra={'P_minus_S':d['P']-d['S'],'X_minus_S':d['X']-d['S'],
               'X_minus_X_out':d['X']-d['X_out'],'interaction':d['SP']-d['P']-d['S']}
        extra.update(shap_S=.5*(d['S']+d['SP']-d['P']),shap_P=.5*(d['P']+d['SP']-d['S']))
        assert np.max(abs(extra['shap_S']+extra['shap_P']-d['SP']))<1e-10
        assert np.max(abs(extra['shap_P']-extra['shap_S']-extra['P_minus_S']))<1e-10
        mask={k:b.cpu().numpy() for k,b in gq[tag].items()}
        assert np.max(abs(d['X_out']-d['X']*mask['outside']))<1e-10
        parts={}
        for k,b in d.items():
            by={n:float((b*m).mean()) for n,m in mask.items()}
            assert abs(sum(by.values())-b.mean())<1.e-8
            parts[k]=dict(split=by,gain=float(b.clip(0).mean()),cost=float((-b).clip(0).mean()),
                 win=int((np.bincount(y,weights=b)>0).sum()),harmed=int((b<0).sum()),
                 helped=int((b>0).sum()),over_raw=interval(a[k]-raw[:,0],y))
        out[tag]=dict(change={k:interval(b,y) for k,b in {**d,**extra}.items()},
           parts=parts,classes={name:{k:float(z[y==i].mean()) for k,z in a.items()} for i,name in enumerate(names)})
    return agg,out


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    p,q,heads,bases,sha,ck=freeze(j,v)
    names,L,Y,pi=labels(j)
    ids,sha['label_ids_eval.json']=tags(names,p.device)
    iq=ids[Y]
    gallery=t.empty_like(L).scatter_(0,pi,L)
    assert t.equal(gallery[pi],L)
    ip=ids[gallery]
    hp=heads['photo']
    ps=swap(p,hp,ip)
    ing,gp=classify(hp,ip)
    rows,ranks,gq={},{},{}
    for tag in TAGS:
        h=heads[tag]
        has,gq[tag]=classify(h,iq)
        full=tag=='four'
        ck[tag]=spot(q[tag],p,h,hp,iq,ip,full)
        for z in slices(len(Y)):
            x=q[tag][z]
            out=audit_block(x,swap(x,h[z],iq[z]),h[z],iq[z],has[z],p,ps,hp,ing,bases[tag][z],full)
            for k,s in out.items():
                key=tag+'_'+k
                a,r=measure(s[:,pi],L,Y[z],True)
                if key not in ranks:ranks[key]=t.empty(len(Y),len(L),dtype=t.float32)
                ranks[key][z]=r
                rows.setdefault(key,[]).append(a)
        print(j,tag,'evaluated',flush=True)
    rows={k:t.cat(z) for k,z in rows.items()}
    counts={tag:{k:int(z.sum()) for k,z in group.items()} for tag,group in dict(gq,photo=gp).items()}
    metrics,groups=summarize(j,rows,names,Y,gq)
    old='matched_grade_'+j+'.json'
    sha[old]=verified((old,'matched_grade'))
    reference=json.loads(Path(old).read_bytes())['metrics']
    ck['replay']=max(float(abs(np.subtract(metrics[k+'_base'],reference['p376_'+k])).max()) for k in TAGS)
    assert ck['replay']<1e-7
    print(j,counts,flush=True)
    print(j,'diagnostics',{k:round(a[0],4) for k,a in metrics.items()},flush=True)
    print(j,'P-S',groups['four']['change']['P_minus_S'],flush=True)
    kd=replay(j,rows,ranks,L,Y)
    save('name_exchange',j,dict(oracle_only=True,counts=counts,metrics=metrics,groups=groups,kd=kd,
        check=ck,inputs=sha,seconds=time.monotonic()-start,workers=9,device=t.cuda.get_device_name(),
        peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    model=load()
    for j in '12':run(j,model)
    print('DONE')
