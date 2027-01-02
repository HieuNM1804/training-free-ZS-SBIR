"""Destroy alignment to the vocabulary while preserving all angles between erasures."""
from direct_core import features,post,labels,init,save,t,np,verified,interval,independent
from ranking_depth import measure,metrics
from template_retention import report
from ink_contrast import tilt
from word_sensitivity import bank,load
from torch.nn.functional import normalize
import time,multiprocessing as mp,json
from pathlib import Path

SEEDS=('rot42','rot43','rot44')
CHECK=('p376','test','linear','isotropic','flip',*SEEDS)


def rotations(T):
    out={}
    for k in SEEDS:
        gen=t.Generator(device=T.device).manual_seed(int(k[-2:]))
        a=t.randn((511,511),device=T.device,dtype=T.dtype,generator=gen)
        q,r=t.linalg.qr(a)
        out[k]=q*r.diagonal().sign()
    return out


def transform(q,x,o):
    # H = I - 2 vv^T maps the normalized sketch to e1.
    if o is None:return 2*(x@q.unsqueeze(-1))*q[:,None]-x
    h=q.clone()
    h[:,0]-=1
    v=normalize(h)
    def reflect(z):return z-2*(z@v.unsqueeze(-1))*v[:,None]
    a=reflect(x)
    b=t.cat([a[:,:,:1],a[:,:,1:]@o],2)
    return reflect(b)


def weights(Q,X,act,T,op,fixed):
    q=post(Q.double(),T)
    u=normalize(Q.double())
    i,k=t.where(act)
    n=act.sum(1,keepdim=True).double()
    assert n.min()>0
    def pool(x):
        y=x.new_zeros((len(Q),x.shape[1])).index_add_(0,i,x)
        return y/n
    def spread(x):return pool((x-pool(x)[i]).square()).sqrt()
    def response(x):
        logit=(90*x[i,k])@T.T
        s=spread(logit.log_softmax(1))
        return tilt(q,t.where(n>1,s,0.))
    x=X.double()
    result=dict(test=response(x),p376=q)
    for key,o in op.items():
        result[key]=response(transform(u,x,o))
    result['flip']=response(transform(u,x,None))
    a=x[i,k]
    M=q@T
    linear=spread(a@T.T-(a*M[i]).sum(1,keepdim=True))
    result['linear']=tilt(q,linear)
    h=u@T.T-(u*M).sum(1,keepdim=True)
    norm2=T.square().sum(1)[None]+M.square().sum(1,keepdim=True)-2*M@T.T
    var_par=spread((a*u[i]).sum(1,keepdim=True)).square()
    var_perp=spread(a).square().sum(1,keepdim=True)-var_par
    iso=var_par*h.square()+var_perp*(norm2-h.square())/511
    result['isotropic']=tilt(q,iso.clamp_min(0).sqrt())
    result['dist']=tilt(q,norm2.clamp_min(0).sqrt())
    result.update({k:tilt(q,r) for k,r in fixed.items()})
    return result


def official(k):
    it=metrics.metric_batches(zip(ranks[k],ys),ls,0 if split=='1' else 200,100 if split=='1' else 200,1)
    kd=100*t.cat(list(it)).double()
    err=float((kd-rows[k][:,[int(split)-1,int(split)+1]]).abs().max())
    assert err<.001
    return dict(n=len(ys),mean=kd.mean(0).tolist(),err=err)


def validate(Q,X,A,T,B,op):
    x=X[:126].double()
    q=normalize(Q[:126].double())
    err={}
    for k,o in [*op.items(),('flip',None)]:
        w=transform(q,x,o)
        err[k]=[float((x@x.mT-w@w.mT).abs().max()),float(((x-w)@q.unsqueeze(-1)).abs().max())]
        assert max(err[k])<1e-10
    def evaluate(idx,b):
        d=weights(Q[idx],X[idx],A[idx],T,op,{})
        p=post(b.double(),T)
        return sum(d[k] for k in ['test','rot42','linear','isotropic'])@p.T
    ck=independent(evaluate,t.arange(len(Q),device=T.device),B)
    assert max(ck['max_abs'])<1e-9
    ck['gram']=err
    return ck


@t.inference_mode()
def run(j,tab):
    global ranks,ys,ls,rows,split
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    op=rotations(T)
    fixed=dict(length=tab[:,1].sqrt(),proj=tab[:,0].sqrt())
    P=post(B.double(),T)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    file='erase'+j+'.npz'
    hashes[file]=verified((file,'stroke_erase'))
    with np.load(file) as src:
        X,act=[t.tensor(src[k],device=T.device) for k in ('removed','active')]
    ck=validate(Q,X,act,T,B,op)
    names,L,Y,pi=labels(j)
    ys,ls,split=Y.cpu(),L.cpu(),j
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in CHECK}
    rows={}
    stats={}
    for i in range(0,len(Q),144):
        sl=slice(i,i+144)
        d=weights(Q[sl],X[sl],act[sl],T,op,fixed)
        d['two']=(d['p376']+post(Z[sl].double(),T))/2
        for k in ['fp',*d]:
            if k!='fp':stats.setdefault(k,[]).append((d['p376'].argmax(1)!=d[k].argmax(1)).double())
            s=F[sl]@H.T if k=='fp' else d[k]@P.T
            a,r=measure(s[:,pi],L,Y[sl],k in ranks)
            rows.setdefault(k,[]).append(a)
            if r is not None:ranks[k][sl]=r
        if i%4320==0:print(j,i,round(time.monotonic()-start,1))
    out=report(j,names,rows,L,Y,ck,hashes)
    rows={k:t.cat(v) for k,v in rows.items()}
    y=ys.numpy()
    def ci(a):return [interval(a[:,i].numpy(),y) for i in [int(j)-1,int(j)+1,4,5,8,9]]
    mean=sum(rows[k] for k in SEEDS)/len(SEEDS)
    out['real_minus_rotation']=ci(rows['test']-mean)
    out['linear_minus_isotropic']=ci(rows['linear']-rows['isotropic'])
    out['rotation_minus_p376']=ci(mean-rows['p376'])
    print(j,out['real_minus_rotation'][0],out['linear_minus_isotropic'][0])
    ref='ink_contrast_'+j+'.json'
    hashes[ref]=verified((ref,'ink_contrast'))
    out['replay']=out['metrics']['test'][0]-json.loads(Path(ref).read_bytes())['metrics']['test'][0]
    assert abs(out['replay'])<.001
    with mp.get_context('fork').Pool(processes=len(ranks)) as pool:
        out['kd']=dict(zip(ranks,pool.map(official,list(ranks))))
    ranks.clear()
    out.update(changed={k:float(t.cat(v).mean()) for k,v in stats.items()},workers=len(CHECK),seconds=time.monotonic()-start)
    save('ink_geometry',j,out)


if __name__=='__main__':
    init()
    with t.inference_mode():table=bank(load())[0]
    for j in '12':run(j,table)
    print('DONE')
