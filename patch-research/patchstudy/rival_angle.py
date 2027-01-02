"""Exact conditional expectation given angle. Analysis of class means, never a scoring rule."""
from patch_gains_replay import centroids
from patch_transfer import *
from direct_ablation import earlier


def angles(x,src,dst,y,ap):
    # Expected displacements. Linearity holds for margins, not AP.
    f=x[:,0].double()
    unit=t.nn.functional.normalize(f,dim=1)
    scores=f@src.T
    rival=scores.scatter_(1,y[:,None],-t.inf).argsort(dim=1,descending=True,stable=True)
    first,second=rival[:,0],rival[:,1]
    choice=ap[:,1:]>=ap[:,1:].amax(1,True)-1.e-8
    w=choice.double()/choice.sum(1,True)
    z=x[:,1:].double()
    near=(x[:,1:]*x[:,:1]).sum(2).argmax(1)
    rows=t.arange(len(f),device=f.device)
    proj=(unit[:,None]*z).sum(2)
    r=z-unit[:,None]*proj[:,:,None]
    lengths=r.norm(dim=2)
    assert lengths.min()>1.e-9
    dirs=r/lengths[:,:,None]
    ref=(w@t.ones(49,1,device=f.device,dtype=f.dtype))
    assert (ref-1).abs().max()<1.e-7
    kept=(~choice).double()
    # No distinct loser when all AP values tie; use uniform expectation in that case.
    count=kept.sum(1,True)
    kept=t.where(count==0,t.ones_like(kept)/49.,kept/count.clamp_min(1))
    avg=lambda a,weights=w:(weights[:,None,:]@a).squeeze(1)
    parallel=unit*(w*proj).sum(1,True)-f
    tangent=avg(r)
    radius=(w*lengths).sum(1,True)
    rest=avg(dirs,kept)*radius
    nearest=dirs[rows,near]*radius
    assert (avg(z)-(f+parallel+tangent)).abs().max()<1.e-7
    assert abs((unit*tangent).sum(1)).max()<1.e-7
    def stats(delta):
        shift=1000*(delta@dst.T)
        a,b,c=[shift[rows,i] for i in (y,first,second)]
        d=(shift.sum(1)-a-b-c)/(shift.shape[1]-3)
        return t.stack([a,b,c,d,a-b,a-c,a-d,c-b,d-b,((c+(shift.shape[1]-3)*d)/(shift.shape[1]-2))-b],1)
    tags=['positive','first','second','rest','gap1','gap2','gap_rest','extra_vs_second','extra_vs_rest','extra_all']
    vectors=dict(true=avg(z)-f,angle=parallel,tangent=tangent,reverse=parallel-tangent,others=parallel+rest,
                 near=parallel+nearest,vs_others=tangent-rest,vs_near=tangent-nearest)
    data={k:stats(a) for k,a in vectors.items()}
    assert abs(data['true']-data['angle']-data['tangent']).max()<1.e-6
    return {k:dict(zip(tags,v.cpu().numpy().T)) for k,v in data.items()},int((count==0).sum())


def report(x,h,y,gl,loc,classes,folds,aps,j):
    c=int(j)-1
    means=[centroids(h[subset],gl[subset]) for subset in folds]
    results={}
    counts=[]
    for i in range(2):
        item,n=angles(x,means[i],means[1-i],y,aps[i][:,:,c])
        counts.append(n)
        for k,row in item.items():
            d=results.setdefault(k,{})
            for name,v in row.items():
                z=np.bincount(loc,weights=v)/np.bincount(loc)
                d[name]=d.get(name,0.)+.5*z
    return {k:{n:interval(v,classes) for n,v in data.items()} for k,data in results.items()},counts


@t.inference_mode()
def run(j):
    start=time.monotonic()
    q,g,sha,_=load_bank(j)
    old=earlier(j,sha,'patch_transfer')
    prior=earlier(j,sha,'patch_gains_replay')
    _,files,gl,qs,y=paths('sketchy_'+j)
    _,L,Y,pi=labels(j)
    gl=gl.numpy()
    src,loc,wrong,alt=sources(files,qs,gl,y.numpy())
    folds,info=partition(j,files,gl,pi)
    assert info==old['partition']
    x=t.cat([q[0][:,None],q[1]],1)
    h=g[0]
    del q,g
    print(j,'input',x.size(),flush=True)
    aps=[]
    kd=[]
    for i,subset in enumerate(folds):
        a,k=audit(x,h[subset],t.tensor(gl,device=pi.device)[subset],Y)
        print(j,'fold',i,k,flush=True)
        aps.append(a)
        kd.append(k)
    result,counts=report(x,h,Y,t.tensor(gl,device=h.device),loc,gl[src],folds,aps,j)
    checks={}
    for a,b in [('extra_all','extra_hard'),('positive','shift_pos'),('first','shift_hard')]:
        checks[a]=abs(result['true'][a][0]-prior['diagnostic_only']['fp'][b][0])
        assert checks[a]<1.e-4,checks
    print(j,{k:(v['extra_vs_second'],v['extra_all'][0]) for k,v in result.items()},flush=True)
    save('rival_angle',j,dict(inputs=sha,diagnostic_only=result,partition=info,kd_audit=kd,seed=42,
        bootstrap_by_class=10000,seconds=time.monotonic()-start,workers=10,endpoint_errors=checks,
        all_tied=counts,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
