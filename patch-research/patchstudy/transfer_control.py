"""Post-hoc controls only. Access to class labels, source IDs and scores on a disjoint fold."""
from patch_transfer import sources,partition,load_bank,audit,paths,labels,save,init,t,np,time,interval
from direct_ablation import earlier


def pair_control(x,loc,wrong,classes):
    n=len(loc)
    dev=x.device
    idx=t.arange(n,device=dev)
    loc=t.as_tensor(loc,device=dev)
    pos=n+t.as_tensor(wrong,device=dev)[loc]
    c=t.as_tensor(classes,device=dev)
    valid=c[:,None]!=c[loc][None,:]
    assert valid.shape==(len(c),n)
    rng=np.random.default_rng(42)
    ids=np.stack([rng.choice(np.flatnonzero(classes!=k),size=int((classes==k).sum())) for k in np.unique(classes)])
    alt=np.zeros(len(c),dtype=int)
    for k,ii in enumerate(ids):alt[classes==k]=ii
    random=n+t.as_tensor(alt,device=dev)[loc]
    sim=x[:n,0]@x[n:,0].T
    ref=sim[idx,pos-n]
    diff=(sim-ref[:,None]).abs().masked_fill(~valid.T,t.inf)
    distance,which=diff.min(1)
    assert (c[which]!=c[loc]).all() and (c[random-n]!=c[loc]).all()
    return dict(source=n+loc,same=pos,random=random,matched=n+which),distance,ref,sim[idx,which]


def grade_target(x,a,b,pairs):
    n=len(pairs['same'])
    sel=t.arange(n,device=x.device)
    p=x[:n,1:]
    d=b[:n,1:]
    results=dict(fp=b[:n,0])
    ok=(a[:n,1:]>=a[:n,1:].amax(1,True)-1.e-8).double()
    ok=ok/ok.sum(1,True)
    thresh=d.topk(3,1).values[:,2:3]
    strict_or_tie=d>=thresh-1.e-8
    on_boundary=(d-thresh).abs()<=1.e-8
    higher=d>thresh+1.e-8
    chance=(3-higher.sum(1,True)).double()/on_boundary.sum(1,True).clamp_min(1)
    results['top3_share']=100*(ok*(higher.double()+on_boundary*chance)).sum(1)
    results['top3_inclusive']=100*(ok*strict_or_tie).sum(1)
    for name,images in pairs.items():
        photo=x[images,1:]
        F=x[images,0]
        values=a[images,1:]
        best=(values>=values.amax(1,True)-1.e-8).double()
        best=best/best.sum(1,True)
        loc=(p@F[:,:,None]).squeeze(2).argmax(1)
        results['full_'+name]=d[sel,loc]
        matched=(photo@p.mT).argmax(2)
        score=d.gather(1,matched)
        results['best_'+name]=(best*score).sum(1)
        near=(photo@F[:,:,None]).squeeze(2).argmax(1)
        results['near_'+name]=score[sel,near]
    for k in ('full','best','near'):
        for target in ('source','random','matched'):
            results[k+'_same_minus_'+target]=results[k+'_same']-results[k+'_'+target]
        results[k+'_same_minus_fp']=results[k+'_same']-results['fp']
    return results


def aggregate(x,ids,loc,classes,aps,tag,col,prior):
    rows=[grade_target(x,a[:,:,col],b[:,:,col],ids[0]) for a,b in [aps,aps[::-1]]]
    z={k:((rows[0][k]+rows[1][k])/2).cpu().numpy() for k in rows[0]}
    gap,ref,alt=[r.cpu().numpy() for r in ids[1:]]
    z.update(cosine_gap=gap,cosine_same=ref,cosine_matched=alt)
    out={}
    for key,mask in [('all',np.ones(len(loc),bool)),('matched',gap<=.001)]:
        count=np.bincount(loc[mask],minlength=len(classes))
        valid=count>0
        v={k:interval(np.bincount(loc[mask],weights=d[mask],minlength=len(classes))[valid]/count[valid],classes[valid])
           for k,d in z.items()}
        if key=='all':
            old=prior['diagnostic_only'][tag]['all']['sketch']
            for k,l in [('best_source','cross'),('best_same','wrong'),('fp','fp'),('top3_inclusive','same_top3')]:
                assert abs(old[l][0]-v[k][0])<1.e-6,(k,l,old[l][0],v[k][0])
        out[key]=dict(queries=int(mask.sum()),sources=int(valid.sum()),classes=len(np.unique(classes[valid])),means=v)
        print(key,tag,int(mask.sum()),{k:round(v[k][0],4) for k in ('fp','full_same','full_matched','best_same','best_matched','near_same','near_matched','top3_share')},flush=True)
    return out


@t.inference_mode()
def run(j):
    start=time.monotonic()
    q,g,sha,_=load_bank(j)
    prior=earlier(j,sha,'patch_transfer')
    assert all(sha[k]==v for k,v in prior['inputs'].items())
    _,files,gl,qs,y=paths('sketchy_'+j)
    _,L,Y,pi=labels(j)
    gl=gl.numpy()
    src,loc,wrong,alt=sources(files,qs,gl,y.numpy())
    folds,info=partition(j,files,gl,pi)
    assert info==prior['partition']
    ix=t.tensor(src,device=pi.device)
    x=t.cat([t.cat([q[0][:,None],q[1]],1),t.cat([g[0][ix,None],g[1][ix]],1)])
    h=g[0]
    del q,g
    y=t.cat([Y,t.tensor(gl[src],device=pi.device)])
    aps=[]
    kd=[]
    for i,subset in enumerate(folds):
        a,k=audit(x,h[subset],t.tensor(gl,device=pi.device)[subset],y)
        print(j,'fold',i,k,flush=True)
        aps.append(a)
        kd.append(k)
    ids=pair_control(x,loc,wrong,gl[src])
    out={tag:aggregate(x,ids,loc,gl[src],aps,tag,i,prior) for i,tag in enumerate(('all','200'))}
    save('transfer_control',j,dict(inputs=sha,diagnostic_only=out,partition=info,kd_audit=kd,
         seed=42,bootstrap_by_class=10000,seconds=time.monotonic()-start,workers=10,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
