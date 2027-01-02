"""One-view token probe. Ground truth and source links are confined to evaluation."""
from fp_reflection import patch_ap
from fp_reflect_encode import tokens,Readouts,load,paths,Images
from matched_grade import family,Interior,variants,cv2
from direct_core import init,features,t,np,labels,interval,post,verified,save,evaluate
from direct_verify import replay
from ranking_depth import measure
from pathlib import Path
import json,time,hashlib

KEYS=('near','flip_pick','paint_pick')
BASE=('fp_raw','fp_two','fp_four','p376_raw','p376_four')


def choose(x,u):
    row=t.arange(len(x),device=x.device)
    # Neither the candidate photos nor any gallery information enter the selection.
    picks={}
    for k,w in zip(KEYS,[x[:,0],u[:,1,0],u[:,2,0]]):
        picks[k]=(x[:,1:]*w[:,None]).sum(-1).argmax(1)
    codes={k:x[row,p+1] for k,p in picks.items()}
    return codes,picks


def verify(j,model,x,u,H,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        v=variants(model.v,raw,a)
        h=tokens(model,t.stack([Images(g)[k] for k in ig]).cuda())[:,0]
        codes,p=choose(tokens(model,raw),v)
        return t.stack([codes[k]@h.T for k in KEYS],1),t.stack(list(p.values()),1)
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    codes,p=choose(x[iq],u[iq])
    ref=t.stack([codes[k]@H.T for k in KEYS],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    solo=[calc([i],[h]) for i,h in zip(iq,ig)]
    a=t.stack([e[0][0,:,0] for e in solo])
    b,sel=calc(iq,ig)
    c,sc=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d,sd=calc(iq,high+ig)
    e,se=calc(iq[::-1]+iq,ig)
    assert t.equal(sel,t.cat([z[1] for z in solo])) and t.equal(sel,t.stack(list(p.values()),1))
    assert t.equal(sc[:n].flip(0),sel) and t.equal(sel,se[n:]) and t.equal(sd,sel)
    errors=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,k:k+n].flip([0,2]),
            b-c[:n,:,k+n:].flip(0),b[:3]-c[n:,:,k+n:],b-d[:,:,k:],d-ref[:,:,high+ig],
            b-e[n:],b-e[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errors]).amax(0)
    assert float(mx.max())<2.e-4
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,identical_choices=True,tol=2e-4,
             higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())



def freeze(j,model):
    _,H,_,B,T,V,sha=features(j)
    x=V.cuda()
    src='matched'+j+'.npy'
    sha[src]=verified((src,'matched_encode'))
    u=t.as_tensor(np.load(src),device=T.device)
    check=verify(j,model,x,u,H)
    print(j,'verified',check,flush=True)
    codes,pick=choose(x,u)
    check['pick_sha']={k:hashlib.sha256(v.cpu().numpy()).hexdigest() for k,v in pick.items()}
    T=T.double()
    P=post(B.double(),T)
    S={k:H.new_empty(len(x),len(H),dtype=t.float64 if k.startswith('p376') else t.float32) for k in BASE+KEYS}
    for i in range(0,len(x),384):
        z=slice(i,i+384)
        f,q=family(u[z],T)
        for k in ('raw','four'):
            S['fp_'+k][z]=f[k]@H.T
            S['p376_'+k][z]=q[k]@P.T
        S['fp_two'][z]=f['two']@H.T
        for k in codes:S[k][z]=codes[k][z]@H.T
    print(j,'fixed independent scores',flush=True)
    return x,H,S,pick,sha,check


def reference(j,x,H,S,pick,pi,Y,L,hard):
    # Use each source separately. Only the evaluator sees the source and class links.
    names,g,gl,q,y=paths('sketchy_'+j)
    files={(p.parent.name,p.stem):i for i,p in enumerate(g)}
    own=[files[(p.parent.name,p.stem.rsplit('-',1)[0])] for p in q]
    device=x.device
    source=t.tensor(sorted(set(own)),device=device)
    loc=t.searchsorted(source,t.tensor(own,device=device))
    cls=gl.cuda()[source]
    assert t.equal(y.cuda(),Y) and t.equal(cls[loc],Y)
    assert (t.bincount(cls)==100).all()
    ext=t.tensor([p.stem.startswith('ext_') for p in g],device=device)
    assert not ext[source].any()
    mask=ext[pi]
    ii=pi[mask]
    l=L[mask]
    assert t.bincount(l).numel()==len(names) and (t.bincount(l)>0).all()
    print(j,'source/heldout',len(source),len(ii),flush=True)
    ap,kd=patch_ap(j,x,H[ii],l,Y,t.arange(len(ii),device=device))
    # The main evaluator also asks for depths >100. Here some classes have <100.
    def ext_ap(z):
        return t.cat([evaluate(a[:,ii],l,b,j)[:,0] for a,b in zip(z.split(256),Y.split(256))]).double()
    f=ext_ap(S['fp_raw'])
    out={'fp_raw':f,'fp_two':ext_ap(S['fp_two']),'uniform49':ap.mean(1),'oracle49':ap.amax(1)}
    for k,v in pick.items():out[k]=ap.gather(1,v[:,None]).flatten()
    err=max(float(abs(out[k]-ext_ap(S[k])).mean()) for k in pick)
    assert err<.001,err
    # No voting. This is the expected AP if ONE randomly drawn photo selects a patch.
    r=H[source].T.contiguous()
    scores=[]
    for i in range(0,len(x),128):
        z=slice(i,i+128)
        ix=(x[z,1:]@r).argmax(1)
        same=Y[z,None]==cls[None]
        vals=ap[z].gather(1,ix)
        own_ap=vals.gather(1,loc[z,None])[:,0]
        other=((vals*same).sum(1)-own_ap)/99
        wrong=(vals*~same).sum(1)/(len(source)-100)
        # Same FP cosine, different category. A separate control for semantic alignment.
        a=x[z,0]@r
        pos=same.nonzero()[:,1].view(len(vals),100)
        neg,perm=a.masked_fill(same,t.inf).sort(dim=1,stable=True)
        gap=a.gather(1,pos)
        hi=t.searchsorted(neg,gap).clamp(max=len(source)-101)
        lo=(hi-1).clamp(min=0)
        col=t.where((neg.gather(1,hi)-gap).abs()<(neg.gather(1,lo)-gap).abs(),hi,lo)
        wrong_id=perm.gather(1,col)
        assert not same.gather(1,wrong_id).any()
        matched=vals.gather(1,wrong_id).mean(1)
        diff=(a.gather(1,wrong_id)-gap).abs().mean(1)
        oracle=vals.masked_fill(~same,-1).amax(1)
        scores.append(t.stack([own_ap,other,wrong,matched,diff,oracle],1))
    orig,other,wrong,matched,diff,opt=t.cat(scores).T
    out.update(source=orig,other=other,wrong=wrong,matched_wrong=matched,
               expected_true=(orig+99*other)*.01,best_of_100=opt)
    assert (opt<=out['oracle49']+1.e-10).all()
    result=dict(nsrc=len(source),next=len(ii),sha_order=hashlib.sha256(ii.cpu().numpy()).hexdigest(),
                min_ext=int(t.bincount(l).min()),kd=kd,pick_mae=err,matched_abs=float(diff.mean()))
    def stat(a,mask):
        return interval(a.cpu().numpy()[mask],y.numpy()[mask])
    for tag,m in [('all',np.ones(len(Y),bool)),('hard',hard)]:
        result[tag]=dict(n=int(m.sum()),ap={k:stat(v,m) for k,v in out.items()},
            over_fp={k:stat(v-f,m) for k,v in out.items()},
            contrasts={k:stat(v,m) for k,v in dict(source_other=orig-other,other_wrong=other-wrong,
                true_matched=out['expected_true']-matched,other_near=other-out['near'],
                source_near=orig-out['near'],near_paint=out['near']-out['paint_pick']).items()})
        print(j,tag,'held-out',{k:round(v[0],3) for k,v in result[tag]['ap'].items()},flush=True)
    return result


@t.inference_mode()
def run(j,model):
    start=time.monotonic()
    x,H,S,pick,sha,check=freeze(j,model)
    names,L,Y,pi=labels(j)
    col=int(j)-1
    label=Y.cpu().numpy()
    rows,ranks={},{}
    for k,v in S.items():
        parts=[measure(s[:,pi],L,z,True) for s,z in zip(v.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(r) for r in zip(*parts)]
    maps={k:v[:,[col,col+2,4,5,11]].numpy() for k,v in rows.items()}
    means={k:v.mean(0).tolist() for k,v in maps.items()}
    print(j,'full',{k:round(v[0],4) for k,v in means.items()},flush=True)
    old='fp_complement_'+j+'.json'
    sha[old]=verified((old,'fp_complement'))
    prev=json.loads(Path(old).read_bytes())
    check['base_max']=max(float(abs(np.subtract(means[k],v)).max()) for k,v in prev['metrics'].items())
    assert check['base_max']<1.e-7
    hard=np.maximum.reduce([maps[k][:,0] for k in ('fp_raw','fp_four','p376_raw','p376_four')])<50
    assert hard.sum()==prev['groups']['common_four']['n']
    holdout=reference(j,x,H,S,pick,pi,Y,L,hard)
    changed={k:float((p!=pick['near']).float().mean()) for k,p in pick.items()}
    groups={}
    for tag,m in [('all',label>=0),('hard',hard)]:
        groups[tag]=dict(n=int(m.sum()),metrics={k:v[m].mean(0).tolist() for k,v in maps.items()},
            delta={k:[interval(d[m],label[m]) for d in (maps['paint_pick']-maps[k]).T]
                   for k in ('fp_raw','near','fp_two','flip_pick')})
    kd=replay(j,rows,ranks,L,Y)
    save('fp_probe',j,dict(metrics=means,groups=groups,kd=kd,check=check,changed=changed,
        diagnostic_ext_only=holdout,inputs=sha,seconds=time.monotonic()-start,workers=len(S),
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    model=Readouts(load())
    for j in '12':run(j,model)
    print('DONE')
