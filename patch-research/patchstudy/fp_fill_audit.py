"""Independent two-by-three comparison with six CPU KD-SBIR references, no photo aggregation."""
from fp_fill_encode import Space,extract,load,paths,cv2,Path
from fill_choice_encode import visual,Images
from direct_core import features,post,labels,init,save,t,np,verified,interval
from ranking_depth import measure,metrics
import time,json,multiprocessing as mp


KEYS=('fp','fp_odd','fp_shuffle','p376','p376_odd','p376_shuffle')


def infer(q,h,p,T):
    v=q.double()
    visual_scores=v[:,:,0]@h.double().T
    lex=(post(v[:,:,1].flatten(0,1),T)@p.T).view(len(q),3,len(p))
    return t.cat([visual_scores,lex],dim=1)


def replay(j,v,T,Q,H,P):
    _,g,_,q,_=paths('sketchy_'+j)
    def pixels(qi,gi):
        sk=Space([q[i] for i in qi])
        raw,a,ink=[t.stack(z).cuda() for z in zip(*(sk[k] for k in range(len(qi))))]
        z=extract(v,raw,a,ink)
        photos=Images([g[i] for i in gi])
        rgb=t.stack([photos[k] for k in range(len(gi))]).cuda()
        h,_,b,_=visual(v,rgb)
        return infer(z,h,post(b.double(),T),T)
    n=8
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ie=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    scores=infer(Q[iq],H,P,T)
    high=scores.argmax(2).flatten().tolist()
    single=t.stack([pixels([i],[k])[0,:,0] for i,k in zip(iq,ie)])
    b=pixels(iq,ie)
    c=pixels(iq[::-1]+iq[:2],high+ie[::-1]+ie)
    d=pixels(iq,high+ie)
    e=pixels(iq[::-1]+iq,ie)
    err=[(single-b.diagonal(dim1=0,dim2=2).T).unsqueeze(-1),b-scores[:,:,ie],
         b-c[:n,:,6*n:7*n].flip([0,2]),b-c[:n,:,7*n:].flip(0),
         b[:2]-c[n:,:,7*n:],b-d[:,:,6*n:],d-scores[:,:,high+ie],b-e[n:],b-e[:n].flip(0)]
    mx=t.stack([x.abs().amax((0,2)) for x in err])
    assert mx.max()<2e-4
    count=(scores.max(2).values>scores[:,:,ie].diagonal(dim1=0,dim2=2).T).sum(0)
    return dict(errors=mx.tolist(),max_abs=mx.amax(0).tolist(),strict_higher=count.tolist(),tol=2e-4)


def official(key):
    z=rankings[key]
    ref=rows[key][:,[int(split)-1,int(split)+1]]
    it=metrics.metric_batches(zip(z,ys),ls,0 if split=='1' else 200,100 if split=='1' else 200,1)
    kd=100*t.cat(list(it)).double()
    err=float((kd-ref).abs().max())
    assert err<.001
    return dict(means=kd.mean(0).tolist(),error=err,n=len(ys))


@t.inference_mode()
def run(j,v):
    global rankings,rows,ys,ls,split
    for _ in range(600):
        log=Path('fp_fill_encode.log').read_text()
        if 'fp_fill_encode_'+j+'.json ' in log:break
        if 'Traceback' in log:raise RuntimeError(log[-430:])
        time.sleep(2)
    else:raise TimeoutError(j)
    F,H,Q,B,T,V,hashes=features(j)
    path='fp_fill'+j+'.npy'
    hashes[path]=verified((path,'fp_fill_encode'))
    z=t.tensor(np.load(path),device=T.device)
    assert z.shape==(len(Q),3,2,512)
    T=T.double()
    p=post(B.double(),T)
    check=replay(j,v,T,z,H,p)
    print('replay',j,check['max_abs'])
    names,L,Y,pi=labels(j)
    split,ls,ys=j,L.cpu(),Y.cpu()
    rows={k:[] for k in KEYS}
    rankings={k:t.empty((len(Y),len(L)),dtype=t.float32) for k in KEYS}
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        scores=infer(z[sl],H,p,T)
        for k,s in zip(KEYS,scores.unbind(1)):
            a,r=measure(s[:,pi],L,Y[sl],True)
            rows[k].append(a)
            rankings[k][sl]=r
    rows={k:t.cat(v0) for k,v0 in rows.items()}
    print('scored',j,{k:round(float(v0[:,int(j)-1].mean()),4) for k,v0 in rows.items()})
    # Each child only reads CPU ranks via fork copy-on-write. No CUDA used in children.
    with mp.get_context('fork').Pool(processes=len(KEYS)) as pool:
        kd=dict(zip(KEYS,pool.map(official,KEYS)))
    rankings.clear()
    y=ys.numpy()
    a={k:v0.numpy()[:,[int(j)-1,int(j)+1,4,5,11]] for k,v0 in rows.items()}
    metrics0={k:v0.mean(0).tolist() for k,v0 in a.items()}
    effects={}
    for pre in ('fp','p376'):
        effects[pre+'_odd']=a[pre+'_odd']-a[pre]
        effects[pre+'_shuffle']=a[pre+'_shuffle']-a[pre]
        effects[pre+'_gap']=a[pre+'_odd']-a[pre+'_shuffle']
    for tag in ('odd','shuffle','gap'):
        effects['interaction_'+tag]=effects['p376_'+tag]-effects['fp_'+tag]
    ref='negative_space_'+j+'.json'
    hashes[ref]=verified((ref,'negative_space'))
    old=json.loads(Path(ref).read_bytes())['metrics']
    diff={k:(np.array(metrics0[k])[:2]-old[r][:2]).tolist() for k,r in
          [('fp','fp'),('p376','p376'),('p376_odd','test'),('p376_shuffle','shuffle')]}
    assert max(abs(x) for k,v0 in diff.items() if k!='p376_shuffle' for x in v0)<.01
    print('changes including corrected shuffle support',diff)
    study={k:[interval(col,y) for col in val.T] for k,val in effects.items()}
    by_class={n:{k:float(row[y==i,0].mean()) for k,row in a.items()} for i,n in enumerate(names)}
    print('official',j,kd)
    print('effects',j,{k:v0[0] for k,v0 in study.items()})
    save('fp_fill_audit',j,dict(keys=KEYS,metrics=metrics0,kd=kd,delta=study,classes=by_class,
        check=check,inputs=hashes,rerun=diff,workers=len(KEYS),device=t.cuda.get_device_name(),
        peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
