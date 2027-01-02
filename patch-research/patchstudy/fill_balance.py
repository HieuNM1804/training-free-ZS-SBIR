"""Explain six existing rankings. No new inference rule."""
import time,json
from pathlib import Path
from fp_fill_audit import KEYS,infer
from direct_core import init,features,post,labels,verified,interval,t,np,save
from ranking_depth import measure
from direct_verify import replay


def contrast(A,B,y,j):
    d=B[:,int(j)-1]-A[:,int(j)-1]
    g=np.maximum(d,0)
    loss=np.maximum(-d,0)
    mu=np.bincount(y,d)/np.bincount(y)
    w=(A[:,4]>0)
    v=(B[:,4]>0)
    n=len(d)
    boot={k:interval(a,y) for k,a in dict(gain=g,harm=loss,net=d,
            rescued=100.*(w&~v),spoiled=100.*(v&~w),absolute=abs(d),
            class_absolute=abs(mu[y]),major_gain=100.*(d>=5),major_harm=100.*(d<=-5)).items()}
    within=abs(d).mean()-abs(mu[y]).mean()
    between=abs(mu[y]).mean()-abs(d.mean())
    assert np.isclose(g.mean()-loss.mean(),d.mean())
    assert np.isclose(within+between,2*min(loss.mean(),g.mean()))
    return dict(ci=boot,median_abs=float(np.median(abs(d))),within=within,between=between,
                best=float(np.maximum(A[:,int(j)-1],B[:,int(j)-1]).mean()),
                n=n,rescued=int((w&~v).sum()),spoiled=int((v&~w).sum()),
                gain5=int((d>=5).sum()),loss5=int((d<=-5).sum()),positive_classes=int((mu>0).sum()))


@t.inference_mode()
def run(j):
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    p=post(B.double(),T)
    file='fp_fill'+j+'.npy'
    ref='fp_fill_audit_'+j+'.json'
    hashes[file]=verified((file,'fp_fill_encode'))
    hashes[ref]=verified((ref,'fp_fill_audit'))
    old=json.loads(Path(ref).read_bytes())
    assert all(old['inputs'][k]==v for k,v in hashes.items() if k!=ref)
    z=t.tensor(np.load(file),device=T.device)
    names,L,Y,pi=labels(j)
    rows={k:[] for k in KEYS}
    ranks={k:t.empty(len(Y),len(L),dtype=t.float32) for k in KEYS}
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        for k,s in zip(KEYS,infer(z[sl],H,p,T).unbind(1)):
            a,r=measure(s[:,pi],L,Y[sl],True)
            rows[k].append(a)
            ranks[k][sl]=r
    rows={k:t.cat(a) for k,a in rows.items()}
    y=Y.cpu().numpy()
    col=int(j)-1
    a={k:r.numpy() for k,r in rows.items()}
    metrics={k:r[:,[col,col+2,4,5,11]].mean(0).tolist() for k,r in a.items()}
    err=max(np.abs(np.subtract(r,old['metrics'][k])).max() for k,r in metrics.items())
    assert err<1e-7,err
    result={}
    for key in ('fp','p376'):
        x,o,s=a[key],a[key+'_odd'],a[key+'_shuffle']
        d,e=o[:,col]-x[:,col],s[:,col]-x[:,col]
        same=np.minimum(np.maximum(d,0),np.maximum(e,0))
        harm=np.minimum(np.maximum(-d,0),np.maximum(-e,0))
        assert np.isclose(2*(same+harm).mean(),(abs(d)+abs(e)-abs(d-e)).mean())
        result[key]=dict(odd=contrast(x,o,y,j),shuffle=contrast(x,s,y,j),location=contrast(s,o,y,j),
                         overlap_gain=interval(same,y),overlap_harm=interval(harm,y))
        print(j,key,{k:round(r[0],3) for k,r in result[key]['odd']['ci'].items()})
    kd=replay(j,rows,ranks,L,Y)
    save('fill_balance',j,dict(metrics=metrics,balance=result,hashes=hashes,err=err,kd=kd,
        workers=len(KEYS),seconds=time.monotonic()-start,device=t.cuda.get_device_name()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
