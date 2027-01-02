"""A word chooses a sketch patch. Exact expectation, without a word shortlist or gallery state."""
from fp_reflection import patch_ap
from fp_reflect_encode import tokens,Readouts,load,paths,Images
from matched_grade import family,Interior,variants,cv2
from direct_core import init,features,t,np,labels,interval,post,verified,save
from direct_verify import replay
from ranking_depth import measure
from error_triad import tags
from pathlib import Path
import json,time,hashlib

KEYS=('top','uniform','lexical_vector','word_pick')
BASE=('fp_raw','fp_four','p376_raw','p376_four')


def choose(x,q,T):
    patch=x[:,1:].double()
    idx=(patch@T.T).argmax(1)
    row=t.arange(len(x),device=x.device)
    peak=q.argmax(1)
    top=idx[row,peak]
    def expectation(w):
        mass=q.new_zeros((len(x),49)).scatter_add_(1,idx,w)
        assert abs(mass.sum(1)-1).max()<1.e-10
        return (mass[:,None]@patch).squeeze(1)
    return dict(top=patch[row,top],uniform=expectation(t.full_like(q,1/len(T))),
                lexical_vector=q@T,word_pick=expectation(q)),idx,t.stack([peak,top],1)


def verify(j,model,x,u,H,T,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        v=variants(model.v,raw,a)
        h=tokens(model,t.stack([Images(g)[k] for k in ig]).cuda())[:,0].double()
        codes,_,p=choose(tokens(model,raw),family(v,T)[1]["four"],T)
        return t.stack([codes[k]@h.T for k in KEYS],1),p
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    codes,_,p=choose(x[iq],family(u[iq],T)[1]["four"],T)
    ref=t.stack([codes[k]@H.double().T for k in KEYS],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    solo=[calc([i],[h]) for i,h in zip(iq,ig)]
    a=t.stack([e[0][0,:,0] for e in solo])
    b,sel=calc(iq,ig)
    c,sc=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d,sd=calc(iq,high+ig)
    e,se=calc(iq[::-1]+iq,ig)
    assert t.equal(sel,t.cat([z[1] for z in solo])) and t.equal(sel,p)
    assert t.equal(sc[:n].flip(0),sel) and t.equal(sel,se[n:]) and t.equal(sd,sel)
    errors=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,k:k+n].flip([0,2]),
            b-c[:n,:,k+n:].flip(0),b[:3]-c[n:,:,k+n:],b-d[:,:,k:],d-ref[:,:,high+ig],
            b-e[n:],b-e[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errors]).amax(0)
    assert float(mx.max())<2.e-4
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,identical_top_choices=True,tol=2e-4,
             higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())



def freeze(j,model):
    _,H,_,B,T,V,sha=features(j)
    x=V.cuda()
    T=T.double()
    src='matched'+j+'.npy'
    sha[src]=verified((src,'matched_encode'))
    u=t.as_tensor(np.load(src),device=T.device)
    check=verify(j,model,x,u,H,T)
    print(j,'pixel',check,flush=True)
    P=post(B.double(),T)
    h=H.double().T.contiguous()
    S={k:H.new_empty(len(x),len(H),dtype=t.float32 if k.startswith('fp_') else t.float64)
       for k in BASE+KEYS}
    choices=[]
    peaks=[]
    for i in range(0,len(x),96):
        z=slice(i,i+96)
        f,q=family(u[z],T)
        for k in ('raw','four'):
            S['fp_'+k][z]=f[k]@H.T
            S['p376_'+k][z]=q[k]@P.T
        codes,idx,top=choose(x[z],q['four'],T)
        choices.append(idx.byte())
        peaks.append(top)
        for k in codes:S[k][z]=codes[k]@h
        if not i:
            # Compare with explicit expansion over every word.
            a=(x[0,1:].double()@h[:,:11])[idx[0]]
            err=float(abs(q['four'][0]@a-S['word_pick'][0,:11]).max())
            assert err<1.e-10
            check['explicit']=err
        if (i+96)%4800==0:print(j,'frozen',i+96,flush=True)
    choices=t.cat(choices)
    check['patch_ids']=hashlib.sha256(choices.cpu().numpy()).hexdigest()
    print(j,'frozen all',flush=True)
    return x,H,S,choices,t.cat(peaks),sha,check


def audit(j,x,H,idx,top,pi,Y,L,hard,names,sha,maps):
    # No score is computed with a class name. Index the 49 pre-existing AP values after grading.
    ap,kd=patch_ap(j,x,H,L,Y,pi)
    ids,sha['label_ids_eval.json']=tags(names,idx.device)
    good=ids[Y]>=0
    row=t.arange(len(idx),device=idx.device)
    ix=idx[row,ids[Y].clamp(min=0)].long()
    ok=top[:,0]==ids[Y]
    equal=ix==top[:,1]
    assert (good.any() and (ok<=equal).all())
    check=abs(maps['top'][:,0]-ap[row,top[:,1]].cpu().numpy()).mean()
    assert check<.001
    vals={k:v[:,0] for k,v in maps.items()}
    vals.update(true_name=ap[row,ix].cpu().numpy(),best49=ap.amax(1).cpu().numpy())
    y=Y.cpu().numpy()
    res=dict(kd=kd,top_mae=float(check),mapped=int(good.sum()),classes=int((ids>=0).sum()),
             missing=[n for n,i in zip(names,ids.tolist()) if i==-1])
    for k,m in [('mapped',good),('hard',good&t.tensor(hard,device=idx.device)),('guessed',ok),('missed',good&~ok)]:
        mask=m.cpu().numpy()
        if not mask.any():continue
        res[k]=dict(n=int(m.sum()),same_patch=float(equal[m].double().mean()),
            ap={b:float(a[mask].mean()) for b,a in vals.items()},
            true_delta={b:interval((vals['true_name']-vals[b])[mask],y[mask])
                        for b in ('fp_raw','top','word_pick','p376_four')})
        print(j,k,int(m.sum()),{v:round(a,3) for v,a in res[k]['ap'].items()},flush=True)
    return res


@t.inference_mode()
def run(j,model):
    start=time.monotonic()
    x,H,S,idx,top,sha,check=freeze(j,model)
    names,L,Y,pi=labels(j)
    col=int(j)-1
    label=Y.cpu().numpy()
    rows,ranks={},{}
    for k,v in S.items():
        parts=[measure(s[:,pi],L,z,True) for s,z in zip(v.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(r) for r in zip(*parts)]
    del S,v
    maps={k:v[:,[col,col+2,4,5,11]].numpy() for k,v in rows.items()}
    means={k:v.mean(0).tolist() for k,v in maps.items()}
    print(j,'full',{k:round(v[0],4) for k,v in means.items()},flush=True)
    old='fp_complement_'+j+'.json'
    sha[old]=verified((old,'fp_complement'))
    prev=json.loads(Path(old).read_bytes())
    check['base_max']=max(float(abs(np.subtract(means[k],prev['metrics'][k])).max()) for k in BASE)
    assert check['base_max']<.001
    hard=np.maximum.reduce([maps[k][:,0] for k in BASE])<50
    assert hard.sum()==prev['groups']['common_four']['n']
    diag=audit(j,x,H,idx,top,pi,Y,L,hard,names,sha,maps)
    groups={}
    for tag,m in [('all',label>=0),('hard',hard)]:
        groups[tag]=dict(n=int(m.sum()),metrics={k:v[m].mean(0).tolist() for k,v in maps.items()},
            delta={k:[interval(d[m],label[m]) for d in (maps['word_pick']-maps[k]).T]
                   for k in BASE+KEYS[:-1]})
    kd=replay(j,rows,ranks,L,Y)
    save('fp_word_probe',j,dict(metrics=means,groups=groups,kd=kd,check=check,
        diagnostic_name=diag,inputs=sha,seconds=time.monotonic()-start,workers=len(rows),
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    model=Readouts(load())
    for j in '12':run(j,model)
    print('DONE')
