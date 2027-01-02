"""Adjacent-score control. Four sign cells balance the two global preferences."""
from ink_word_source import directions,verify
from stable_terms import *
from direct_core import verified
from direct_ablation import main
from bilateral_diag import collapse
import torch.nn.functional as F


def orthogonal(vec,Q):
    f=vec['fp'].double()
    axis=F.normalize(f,dim=1)
    y=F.normalize(Q.double()-axis*(Q.double()*axis).sum(1,True),dim=1)
    z=t.stack([axis,y],2)
    def drop(v):
        u=v.double()[:,None]
        d=(u-(u@z)@z.mT)[:,0]
        assert (d*f).sum(1).abs().max()<1.e-7 and (d*Q).sum(1).abs().max()<1.e-7
        return d
    return dict(q=Q.double()*90,fp=f*90,ink=vec['ink'].double(),
                **{k+'_res':drop(v) for k,v in vec.items() if k!='fp'})


def pairs(s,good,other,lo,hi):
    keys=list(s)
    out=[]
    for start in range(0,len(good),512):
        ix=(slice(start,start+512),slice(lo,hi))
        a,b=good[ix],other[ix]
        q,f=s['q'][ix],s['fp'][ix]
        # A pair is used only once. Its first member is always a useful word.
        i,u,v=t.where(a[:,:,None]&b[:,None,:]&(abs(q[:,:,None]-q[:,None,:])<=.05))
        sel=(abs(f[i,u]-f[i,v])<=.05)&(f[i,u]!=f[i,v])&(q[i,u]!=q[i,v])
        i,u,v=[z[sel] for z in (i,u,v)]
        out.append((i+start,t.stack([s[k][ix][i,u]-s[k][ix][i,v] for k in keys],1)))
    return keys,*[t.cat(z) for z in zip(*out)]


def paired_summary(arr,Y,keys):
    # Each class resample uses the same class weights for all signs and scores.
    un,ix=np.unique(Y,return_inverse=True)
    k=len(un)
    w=np.random.default_rng(42).multinomial(k,np.full(k,1/k),10000)
    mask=np.isfinite(arr[:,:,0])
    size=np.stack([np.bincount(ix,weights=z,minlength=k) for z in mask.T],1)
    den=w@size
    valid=(den>0).all(1)
    out=dict(valid_bootstrap=int(valid.sum()),classes=k,per_cell=mask.sum(0).tolist())
    if not (size.sum(0)>0).all() or not valid.any():return out
    B=[]
    for z in np.moveaxis(arr,2,0):
        num=np.stack([np.bincount(ix,weights=np.nan_to_num(r),minlength=k) for r in z.T],1)
        B.append(np.r_[np.nanmean(z,0).mean(),((w[valid]@num)/den[valid]).mean(1)])
    ci=lambda v:[float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
    out['win']={k:ci(v) for k,v in zip(keys,B)}
    out['delta']={k:ci(B[keys.index('ink_res')]-v) for k,v in zip(keys,B) if k!='ink_res'}
    assert max(abs(out['win'][k][0]-50) for k in ['q','fp'])<1.e-7
    return out


def analyze(keys,idx,diff,Y,tol):
    used=diff[:,:2].abs().amax(1)<=tol
    i=idx[used]
    d=diff[used]
    cells=(d[:,0]>0).long()+2*(d[:,1]>0).long()
    w=50.+50.*d.sign()
    result=dict(n=int(len(d)),pairs=t.bincount(cells,minlength=4).tolist())
    if not len(i):return result
    means=[]
    for c in range(4):
        mask=cells==c
        val=collapse(w[mask],i[mask],len(Y)) if mask.any() else w.new_zeros(len(Y),len(keys))
        val[t.bincount(i[mask],minlength=len(Y))==0]=float('nan')
        means.append(val)
    z=t.stack(means,1).cpu().numpy()
    for k,mask in [('any',np.isfinite(z[:,:,0]).any(1)),('all_four',np.isfinite(z[:,:,0]).all(1))]:
        y=Y.cpu().numpy()[mask]
        result[k]=dict(n=len(y))
        if len(y):result[k].update(paired_summary(z[mask],y,keys))
    return result


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prior=earlier(j,sha,'ink_word_source')
    writes=earlier(j,sha,'write_encode')['checked']['q']
    name='writes_q'+j+'.npy'
    sha[name]=verified((name,'write_encode'))
    assert sha[name]==writes['sha'] and writes['source']==sha['ce_tokens'+j+'.npy']
    key='fp_ink'+j+'.npy'
    sha[key]=verified((key,'fp_reflect_encode'))
    rec=earlier(j,sha,'fp_reflect_encode')
    assert rec['rgb']==writes['rgb'] and rec['mask']==sha[key]
    ink=t.as_tensor(np.load(key),device='cuda').bool()
    x=t.as_tensor(np.load(name,mmap_mode='c'),device='cuda')
    vec=directions((f,x[:,0],x[:,1]),ink)
    del x
    T=T.double()
    check=verify(j,m,vec,ink,T)
    vec=orthogonal(vec,Q)
    words=prefix(Q,T)
    s={k:t.cat([(v.double()@T.T).gather(1,a) for v,a in zip(z.split(512),words.split(512))])
       for k,z in vec.items()}
    p=post(B.double(),T)
    scores=t.cat([post(x.double(),T)@p.T for x in Q.split(384)])
    print(j,'frozen scores',check,flush=True)
    names,L,Y,pi=labels(j)
    _,files,gl,_,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert info==prior['partition']
    c=int(j)-1
    tables=[]
    kd=[]
    for sub in folds:
        v=p[sub].T
        gt=gl.cuda()[sub]
        order=t.cat([a.argsort(dim=1,descending=True,stable=True).int() for a in v.split(512)])
        u=all_ap(order,gt,len(names),c)
        kd.append(check_words(order,u,gt,c))
        tables.append(u[:,:,0].T.contiguous())
        del v,order
    ap=t.cat([measure(u[:,pi],L,y,False)[0] for u,y in zip(scores.split(384),Y.split(384))]).cuda()[:,c]
    assert abs(float(ap.mean())-earlier(j,sha,'write_covariance')['metrics']['p376'][0])<1.e-6
    useful=(tables[0]>=50)&(tables[1]>=50)
    good=useful[Y[:,None],words]
    other=useful.any(0)[words]&~good
    results={}
    for lab,a,b in [('head',0,32),('tail',32,512)]:
        names,idx,d=pairs(s,good,other,a,b)
        for tol in [.01,.05]:
            r=analyze(names,idx,d,Y,tol)
            results[lab+'_'+str(tol)]=r
            print(j,lab,tol,r['pairs'],r.get('any',{}).get('win',{}).get('ink_res'),flush=True)
    save('ink_conditional',j,dict(seed=42,inputs=sha,check=check,partition=info,word_kd=kd,
        p376_mean=float(ap.mean()),diagnostic_only=results,bootstrap_by_class=10000,workers=10,
        seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':main(run)
