"""Paired patch sign diagnosis, not a deployable method. No labels in direction scores."""
from patch_transfer import *
from direct_core import features,post
from direct_ablation import earlier
from patch_orientation import reflect


def evidence(x,Q,T):
    f=t.nn.functional.normalize(x[:,:1].double(),dim=2)
    p=x[:,1:].double()
    delta=p-(p*f).sum(2,True)*f
    reverse=p-2*delta
    err=[(p@p.mT-reverse@reverse.mT).abs().max(),((p-reverse)*f).sum(2).abs().max()]
    assert max(err)<1.e-9
    T=T.double()
    g=t.cat([post(v.double(),T)@T for v in Q.split(384)])-T.mean(0)
    # Rotate G in local coordinates with a single fixed permutation and signs.
    frame=t.nn.functional.normalize(f[:,0]-t.eye(1,512,dtype=f.dtype,device=f.device),dim=1)
    z=reflect(g,frame)
    rng=np.random.default_rng(42)
    shuffled=z.clone()
    shuffled[:,1:]=z[:,rng.permutation(511)+1]*t.tensor(rng.choice([-1,1],511),device=g.device)
    rot=reflect(shuffled,frame)
    assert ((rot-g)*f[:,0]).sum(1).abs().max()<1.e-10
    assert (rot.norm(dim=1)-g.norm(dim=1)).abs().max()<1.e-10
    def score(d):
        return (delta@d[:,:,None]).squeeze(2).sign()
    pred=dict(language=score(g),image=score(Q.double()),rotated=score(rot),original=t.ones_like(delta[:,:,0]))
    return pred,t.cat([x[:,:1],reverse.float()],1),[float(v) for v in err]


def report(pred,mats,x,loc,classes,c):
    rows=t.arange(len(x),device=x.device)
    near=(x[:,1:]*x[:,:1]).sum(2).argmax(1)
    unit=t.ones_like(pred['image'])/49
    nearest=t.zeros_like(unit)
    nearest[rows,near]=1
    result={}
    for i in range(2):
        a,b=[mats[1-i][k][:,1:,c] for k in range(2)]
        z=a.maximum(b)
        mask=(z>=z.amax(1,True)-1.e-8).double()
        top=mask/mask.sum(1,True)
        u,v=[mats[i][k][:,1:,c] for k in range(2)]
        delta=u-v
        for tag,w in [('all',unit),('near',nearest),('best_axis',top)]:
            data=dict(fp=mats[i][0][:,0,c],tie_pct=(w*(delta.abs()<=1.e-8)).sum(1)*100)
            data['random_ap']=((u+v)*.5*w).sum(1)
            data['perfect_ap']=(u.maximum(v)*w).sum(1)
            for name,side in pred.items():
                data[name+'_accuracy']=(w*(50+50*side*delta.sign())).sum(1)
                data[name+'_ap']=data['random_ap']+(w*side*delta*.5).sum(1)
                if name!='language':
                    data['acc_vs_'+name]=data['language_accuracy']-data[name+'_accuracy']
                    data['ap_vs_'+name]=data['language_ap']-data[name+'_ap']
            data['reverse_ap']=2*data['random_ap']-data['language_ap']
            data['ap_vs_random']=data['language_ap']-data['random_ap']
            data['ap_vs_fp']=data['language_ap']-data['fp']
            holder=result.setdefault(tag,{})
            for key,vv in data.items():
                avg=np.bincount(loc,weights=vv.cpu().numpy())/np.bincount(loc)
                holder[key]=holder.get(key,0)+.5*avg
    return {tag:{k:interval(v,classes) for k,v in data.items()} for tag,data in result.items()}


@t.inference_mode()
def run(j):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    x=V.contiguous().cuda()
    prev=earlier(j,sha,'patch_transfer')
    assert t.equal(x[:,0],f)
    pred,mirror,errors=evidence(x,Q,T)
    print(j,'predictions fixed',errors,flush=True)
    _,files,gl,qs,y=paths('sketchy_'+j)
    _,L,Y,pi=labels(j)
    gl=gl.numpy()
    src,loc,wrong,alt=sources(files,qs,gl,y.numpy())
    folds,info=partition(j,files,gl,pi)
    assert info==prev['partition']
    mats=[]
    kd=[]
    gt=t.tensor(gl,device=x.device)
    for i,subset in enumerate(folds):
        a=[]
        for k,v in enumerate((x,mirror)):
            b,test=audit(v,h[subset],gt[subset],Y)
            kd.append(test)
            a.append(b)
            print(j,i,k,test,flush=True)
        assert t.equal(a[0][:,0],a[1][:,0])
        mats.append(a)
    out={}
    for c,name in enumerate(('all','200')):
        z=report(pred,mats,x,loc,gl[src],c)
        for key,base in [('original_ap','near'),('fp','fp')]:
            assert abs(z['near'][key][0]-prev['diagnostic_only'][name]['all']['sketch'][base][0])<1.e-6
        out[name]=z
        print(j,name,{k:[round(v[q][0],2) for q in ('language_accuracy','image_accuracy','rotated_accuracy',
            'original_accuracy','fp','language_ap','perfect_ap')] for k,v in z.items()},flush=True)
    save('patch_axis',j,dict(inputs=sha,diagnostic_only=out,partition=info,kd_audit=kd,seed=42,
        bootstrap_by_class=10000,seconds=time.monotonic()-start,workers=10,geometry_errors=errors,
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
