"""Oracle-only choice of a rival, independent proposals, fixed gallery and fixed KD-SBIR metrics."""
from name_exchange import freeze,load,cv2,prefix,TAGS
from matched_grade import Interior,Images,variants,visual,family,paths
from direct_core import init,save,labels,interval,verified,t,np,post
from direct_verify import replay
from ranking_depth import measure
from pathlib import Path
import json,time,hashlib


def groups(short,photo,first):
    # If the highest-probability photo word isn't in the sketch list, give it a sentinel.
    same=short[:,:,None]==first
    direct=same.byte().argmax(1).masked_fill(~same.any(1),32)
    local=photo[short].argmax(1)
    return t.stack([direct,local],1).byte()


def pixel(j,v,T,P,heads,bases,n=10):
    _,g,_,s,_=paths('sketchy_'+j)
    iq=np.linspace(0,len(s)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        q=family(variants(v,raw,a),T)[1]
        _,_,b,_=visual(v,t.stack([Images(g)[k] for k in ig]).cuda())
        p=post(b.double(),T)
        return t.cat([groups(prefix(q[key]),p.T,p.argmax(1)) for key in TAGS],1)
    ref=t.cat([groups(heads[key][iq],P[ig].T,heads['photo'][ig,0]) for key in TAGS],1)
    high=t.cat([bases[k][iq].argmax(1) for k in TAGS]).tolist()
    a=t.stack([calc([i],[k])[0,:,0] for i,k in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    assert t.equal(a,b.diagonal(dim1=0,dim2=2).T) and t.equal(b,ref)
    assert t.equal(b,c[:n,:,2*n:3*n].flip([0,2])) and t.equal(b,c[:n,:,3*n:].flip(0))
    assert t.equal(b[:3],c[n:,:,3*n:]) and t.equal(b,d[:,:,2*n:])
    assert t.equal(e[n:],b) and t.equal(e[:n].flip(0),b)
    return dict(exact=True,n=n,high=len(high))


def evaluate(hit,ids,m,col,base,ban=None,check=False):
    # Move a group to the end, preserving all other ranks. The relevance flags stay attached.
    device=hit.device
    n,g=hit.shape
    veto=t.arange(m,device=device)[None,:,None]==ids[:,None]
    count=veto.cumsum(2,dtype=t.int32)
    loc=t.arange(1,g+1,device=device,dtype=t.int32)[None,None]
    rank=t.where(veto,g-count[:,:,-1:]+count,loc-count)
    del count
    h=t.empty_like(veto).scatter_(2,rank.long()-1,hit[:,None].expand(-1,m,-1))
    if check:
        i=veto[0].byte().argsort(dim=1,stable=True)
        assert t.equal(h[0],hit[0][i])
        assert (h.sum(2)==hit.sum(1,keepdim=True)).all()
    cutoff=200 if col else g
    good=h[:,:,:cutoff]
    cum=good.cumsum(2,dtype=t.int32)
    ap=((cum*good)/loc[:,:,:cutoff].double()).sum(2)*100/cum[:,:,-1].clamp_min(1)
    # Preserve original ranking on ties between possible interventions.
    if ban is not None:ap.scatter_(1,ban[:,None].long(),-1.)
    win=ap.max(1)
    keep=win.values<=base+1.e-10
    choice=win.indices.masked_fill(keep,-1)
    best=t.maximum(base,win.values)
    if ban is None:
        first=ap[:,0]
        rand=ap.mean(1)
    else:
        first=base
        rand=(ap.sum(1)+1)/(m-1)
    return t.stack([best,first,rand,choice.double()],1)


def summarize(data,base,y):
    best,first,rand,choice=data.T
    return dict(oracle=interval(best,y),gain=interval(best-base,y),
                first=interval(first-base,y),uniform=interval(rand-base,y),
                count5=int((best-base>=5).sum()),kept=int((choice<0).sum()),
                choice=np.bincount(choice.astype(int)+1).tolist())


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    p,q,head,S,sha,ck=freeze(j,v)
    del q
    T=t.as_tensor(np.load('t_ce.npy'),device=p.device,dtype=t.float64)
    ck['veto_pixel']=pixel(j,v,T,p,head,S)
    P=p.T.contiguous()
    del p,T
    table={}
    for k in TAGS:
        table[k]=t.cat([groups(a,P,head['photo'][:,0]) for a in head[k].split(96)])
        ck['hash_'+k]=hashlib.sha256(table[k].cpu().numpy()).hexdigest()
    del P
    print(j,'independent assignments frozen',flush=True)
    old='name_exchange_'+j+'.json'
    sha[old]=verified((old,'name_exchange'))
    prev=json.loads(Path(old).read_bytes())
    assert ck['score_hash']==prev['check']['score_hash']
    names,L,Y,pi=labels(j)
    col=int(j)-1
    y=Y.cpu().numpy()
    rows,ranks,results={},{},{}
    for k in TAGS:
        parts=[measure(b[:,pi],L,z,True) for b,z in zip(S[k].split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(r) for r in zip(*parts)]
        base=rows[k][:,col].cuda()
        info={a:[] for a in ('wrong_class','photo_first','within32')}
        checks={a:[] for a in info}
        fast=[]
        for i in range(0,len(Y),64):
            z=slice(i,i+64)
            idx=S[k][z][:,pi].argsort(dim=1,descending=True,stable=True)
            h=L[idx]==Y[z,None]
            ids=table[k][z].gather(2,pi[idx][:,None].expand(-1,2,-1))
            for a,id0,m,ban in [('wrong_class',L[idx],len(names),Y[z]),
                    ('photo_first',ids[:,0],32,None),('within32',ids[:,1],32,None)]:
                result=evaluate(h,id0,m,col,base[z],ban,i==0)
                info[a].append(result.cpu())
                # Integer positions make the chosen rankings replayable without subtracting close scores.
                chi=result[:,3].long()
                penalty=(id0.long()==chi[:,None]).long()*len(L)
                pos=t.arange(len(L),device=L.device)[None]+penalty
                packed=t.empty_like(idx).scatter_(1,idx,-pos)
                checks[a].append(packed.int().cpu())
                if a=='within32':
                    one=(id0==0).long()*len(L)+t.arange(len(L),device=L.device)[None]
                    fast.append(t.empty_like(idx).scatter_(1,idx,-one).int().cpu())
        results[k]={}
        for a in info:
            data=t.cat(info[a]).numpy()
            ref=base.cpu().numpy()
            results[k][a]=summarize(data,ref,y)
            key=k+'_'+a
            parts=[measure(b.cuda(),L,z,True) for b,z in zip(t.cat(checks[a]).split(384),Y.split(384))]
            rows[key],ranks[key]=[t.cat(r) for r in zip(*parts)]
            assert abs(rows[key][:,col].numpy()-data[:,0]).max()<1.e-7
        parts=[measure(b.cuda(),L,z,True) for b,z in zip(t.cat(fast).split(384),Y.split(384))]
        key=k+'_suppress_top'
        rows[key],ranks[key]=[t.cat(r) for r in zip(*parts)]
        assert abs((rows[key][:,col]-rows[k][:,col]).mean().item()-results[k]['within32']['first'][0])<1.e-7
        print(j,k,{a:[round(d[b][0],4) for b in ('gain','first','uniform')] for a,d in results[k].items()},flush=True)
    means={k:a[:,[col,col+2,4,5,11]].mean(0).tolist() for k,a in rows.items()}
    assert max(float(abs(np.subtract(means[k],prev['metrics'][k+'_base'])).max()) for k in TAGS)<1.e-7
    kd=replay(j,rows,ranks,L,Y)
    save('one_rival',j,dict(metrics=means,diagnostic=results,check=ck,inputs=sha,kd=kd,
        key='wrong_class, photo_first, within32 are label controls. first is a placeholder for wrong_class.',
        seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),workers=9))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
