"""Exact AP contribution audit. Scores and classes from outside a pair are strictly diagnostic."""
from patch_transfer import *
from direct_ablation import earlier


def centroids(x,c):
    hot=t.nn.functional.one_hot(c).double()
    return (hot.T@x.double())/hot.sum(0)[:,None]


def ap(x,gt,j):
    h=gt.gather(1,x.argsort(dim=1,descending=True,stable=True))
    if j=='2':h=h[:,:200]
    a=h.cumsum(1)
    return 100*(h*a.double()/t.arange(1,h.size(1)+1,device=x.device)).sum(1)/a[:,-1].clamp_min(1)


def effects(j,x,H,y,L,source,target,A,B,col,base):
    qt=x[:,1:]
    idx,u=t.where(A[:,1:]>=A[:,1:].amax(1,True)-1.e-8)
    total=t.bincount(idx,minlength=len(x))
    assert total.min()>0
    chosen=qt[idx,u]
    ref=x[idx,base[idx]]
    ahead=ref.double()@source.T
    c=y[idx]
    hardest=ahead.scatter_(1,c[:,None],-t.inf).argmax(1)
    shift=(chosen-ref).double()@target.T
    read=lambda cols:shift.gather(1,cols[:,None]).flatten()
    wrong=(shift.sum(1)-read(c)-read(hardest))/(shift.shape[1]-2)
    batch_bounds=idx.cpu().numpy()
    err=[]
    rows=[]
    for i in range(0,len(x),48):
        # Same 48 x 50 rows and leading dimensions as routing_cutoff.audit.
        left,right=np.searchsorted(batch_bounds,[i,i+48])
        sl=slice(int(left),int(right))
        raw=(x[i:i+48].reshape(-1,512)@H.T).view(-1,50,len(H))
        a=raw[idx[sl]-i,base[idx[sl]]].double()
        b=raw[idx[sl]-i,u[sl]+1].double()
        gt=c[sl,None]==L[None,:]
        ref_ap=B[idx[sl],base[idx[sl]]]
        win=B[idx[sl],u[sl]+1]
        # Full endpoints come from the locked original ranks. Capture batch roundoff independently.
        err.append(t.stack([(ap(a,gt,j)-ref_ap).abs().max(),(ap(b,gt,j)-win).abs().max()]))
        diff=win-ref_ap
        v=[ref_ap,win,diff]
        for center in [False,True]:
            if center:
                a=a-a.mean(1,True)
                b=b-b.mean(1,True)
            first=ap(t.where(gt,b,a),gt,j)
            other=ap(t.where(gt,a,b),gt,j)
            pos=.5*(diff+first-other)
            neg=.5*(diff+other-first)
            assert abs(pos+neg-diff).max()<1.e-8
            v.extend([pos,neg,pos-neg])
        rows.append(t.stack(v,1))
    full=t.cat([t.cat(rows),t.stack([read(c),read(hardest),wrong,read(c)-read(hardest),
        read(c)-wrong,wrong-read(hardest)],1)*1000],1).cpu().numpy()
    k=['base','selected','gain','positive','negative','pos_minus_neg','center_positive','center_negative',
       'center_pos_minus_neg','shift_pos','shift_hard','shift_rest','margin_hard','margin_rest','extra_hard']
    out=np.zeros((len(x),len(k)))
    np.add.at(out,idx.cpu().numpy(),full)
    out/=total.cpu().numpy()[:,None]
    return out,k,t.stack(err).amax(0).tolist()


def report(x,h,y,gl,loc,classes,folds,aps,j):
    col=int(j)-1
    cts=[centroids(h[subset],gl[subset]) for subset in folds]
    near=(x[:,1:]*x[:,:1]).sum(2).argmax(1)+1
    results={}
    errors=[]
    for key,base in [('near',near),('fp',t.zeros_like(near))]:
        items=[]
        for i,subset in enumerate(folds):
            d,names,e=effects(j,x,h[subset],y,gl[subset],cts[1-i],cts[i],
                        aps[1-i][:,:,col],aps[i][:,:,col],col,base)
            items.append(d)
            errors.append(e)
        s=np.zeros((len(classes),len(names)))
        np.add.at(s,loc,(items[0]+items[1])*.5)
        values=s/np.bincount(loc)[:,None]
        results[key]={n:interval(v,classes) for n,v in zip(names,values.T)}
        print(j,key,{n:results[key][n] for n in ['gain','pos_minus_neg','center_pos_minus_neg','extra_hard']},flush=True)
    return results,np.max(errors,axis=0).tolist()


@t.inference_mode()
def run(j):
    start=time.monotonic()
    q,g,sha,_=load_bank(j)
    old=earlier(j,sha,'patch_transfer')
    prior=earlier(j,sha,'patch_gains')
    _,files,gl,qs,y=paths('sketchy_'+j)
    _,L,Y,pi=labels(j)
    gl=gl.numpy()
    src,loc,wrong,alt=sources(files,qs,gl,y.numpy())
    folds,info=partition(j,files,gl,pi)
    assert info==old['partition']
    ix=t.tensor(src,device=pi.device)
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
    result,errors=report(x,h,Y,t.tensor(gl,device=h.device),loc,gl[src],folds,aps,j)
    ref=old['diagnostic_only']['all' if j=='1' else '200']['all']['sketch']
    for k in ('fp','near'):
        assert abs(result[k]['base'][0]-ref[k][0])<1.e-6
        assert abs(result[k]['selected'][0]-ref['same_patch'][0])<1.e-6
    print(j,'endpoint_errors',errors,flush=True)
    maxshift={k:max(abs(zz[0]-prior['diagnostic_only'][k][n][0]) for n,zz in v.items()) for k,v in result.items()}
    assert max(errors)<1.e-6
    save('patch_gains_replay',j,dict(inputs=sha,diagnostic_only=result,max_mean_shift=maxshift,partition=info,kd_audit=kd,seed=42,
        bootstrap_by_class=10000,seconds=time.monotonic()-start,workers=10,endpoint_errors=errors,
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
