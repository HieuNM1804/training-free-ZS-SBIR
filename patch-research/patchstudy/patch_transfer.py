"""Post-hoc source pairing only. No label-assisted score belongs in the benchmark table."""
from bilateral_bank import load_bank,paths,labels,interval,t,np,time
from routing_cutoff import audit
from direct_core import save,init
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from pathlib import Path
import hashlib


def digest(path):
    with Image.open(path) as im:
        a=np.asarray(im.convert('RGB'))
        return hashlib.sha256(str(a.shape).encode()+a.tobytes()).digest()


def partition(j,files,gl,pi):
    ext=[k for k in pi.cpu().tolist() if files[k].stem.startswith('ext_')]
    rng=np.random.default_rng(42)
    with ThreadPoolExecutor(max_workers=10) as pool:
        hashes=list(pool.map(digest,[files[i] for i in ext]))
    groups={}
    for i,h in zip(ext,hashes):
        groups.setdefault(h,[]).append(i)
    count=np.zeros((2,int(gl.max())+1),dtype=int)
    fold={}
    # Cross-class exact pixel duplicates, if any, remain in one fold.
    values=list(groups.values())
    for ix in rng.permutation(len(values)):
        ids=values[ix]
        c=int(gl[ids[0]])
        f=int(count[0,c]>count[1,c]) if count[0,c]!=count[1,c] else int(rng.integers(2))
        for k in ids:
            fold[k]=f
            count[f,int(gl[k])]+=1
    assert len(fold)==len(ext) and count.min()>0
    p=[[i for i in ext if fold[i]==f] for f in (0,1)]
    assert not set(p[0]).intersection(p[1])
    info=dict(n_ext=len(ext),pixel_groups=len(groups),sizes=[len(z) for z in p],
        min_class=count.min(1).tolist(),fold_sha=[hashlib.sha256(np.asarray(z,dtype='<i8').tobytes()).hexdigest() for z in p])
    return [t.tensor(z,device=pi.device) for z in p],info


def sources(files,qs,gl,y):
    lookup={(p.parent.name,p.stem):i for i,p in enumerate(files)}
    own=np.array([lookup[(p.parent.name,p.stem.rsplit('-',1)[0])] for p in qs])
    src,loc=np.unique(own,return_inverse=True)
    assert np.all(gl[own]==y) and np.all(np.bincount(gl[src])==100)
    assert not any(files[i].stem.startswith('ext_') for i in src)
    # Match one different source in the same class without changing target queries.
    rg=np.random.default_rng(42)
    wrong=np.full(len(src),-1)
    alt=np.full(len(loc),-1)
    for c in np.unique(gl):
        ii=rg.permutation(np.flatnonzero(gl[src]==c))
        wrong[ii]=np.roll(ii,1)
    ids=[np.flatnonzero(loc==i) for i in range(len(src))]
    for i,row in enumerate(ids):
        z=ids[wrong[i]]
        alt[row]=rg.choice(z,len(row),replace=True)
    assert np.all(wrong!=np.arange(len(src))) and np.all(loc[alt]==wrong[loc])
    return src,loc,wrong,alt


def transitions(x,idx,other,source,target):
    # Averages across tied winners avoid awarding an arbitrary location under AP@200.
    i=source[idx,1:]
    d=target[idx,1:]
    ok=(i>=i.amax(1,True)-1.e-8).double()
    ok/=ok.sum(1,True)
    v=x[idx,1:]
    near=(v*x[idx,:1]).sum(2).argmax(1)
    row=t.arange(len(idx),device=idx.device)
    results=dict(fp=target[idx,0],near=d[row,near],best_here=d.amax(1),
                 same_patch=(d*ok).sum(1),same_top3=(100*ok*(d>=d.topk(3,1).values[:,2:3]-1.e-8)).sum(1),
                 mean_patch=d.mean(1),source_all_tied=100.*(i.amax(1)==i.amin(1)).double())
    for side,alt in other.items():
        a=source[alt,1:]
        w=(a>=a.amax(1,True)-1.e-8).double()
        w/=w.sum(1,True)
        sim=x[alt,1:]@v.mT
        match=sim.argmax(2)
        ap=d.gather(1,match)
        results[side]=(w*ap).sum(1)
        results[side+'_pos']=(w*d).sum(1)
        results[side+'_top3']=(100*w*(ap>=d.topk(3,1).values[:,2:3]-1.e-8)).sum(1)
    for key in ('same_patch','cross','wrong','cross_pos','best_here','near'):
        results[key+'_vs_fp']=results[key]-results['fp']
    results['source_effect']=results['cross']-results['wrong']
    results['vs_position']=results['cross']-results['cross_pos']
    results['vs_near']=results['cross']-results['near']
    return results


def pooled(a,y):
    return {k:interval(v,y) for k,v in a.items()}


def report(x,src,loc,wrong,alt,gl,folds,col):
    n=len(loc)
    ns=len(src)
    y=gl[src]
    li=t.tensor(loc,device=x.device)
    sk=t.arange(n,device=x.device)
    ph=n+li
    allrows={}
    for A,B in [folds,folds[::-1]]:
        a,b=A[:,:,col],B[:,:,col]
        match=abs(a[sk,0]-a[ph,0])<=5.
        for key,idx,other in [('sketch',sk,dict(cross=ph,wrong=n+t.tensor(wrong[loc],device=x.device))),
                              ('photo',ph,dict(cross=sk,wrong=t.tensor(alt,device=x.device)))]:
            values=transitions(x,idx,other,a,b)
            kk=list(values)
            arr=t.stack(list(values.values()),1).cpu().numpy()
            for tag,mask in [('all',np.ones(n,dtype=bool)),('within5',match.cpu().numpy())]:
                holder=allrows.setdefault((tag,key),[np.zeros((ns,len(kk))),np.zeros(ns)])
                np.add.at(holder[0],loc[mask],arr[mask])
                np.add.at(holder[1],loc[mask],1)
    result={}
    for tag in ('all','within5'):
        pair=[]
        for key in ('sketch','photo'):
            sums,num=allrows[tag,key]
            valid=num>0
            values=sums[valid]/num[valid,None]
            d=dict(zip(kk,values.T))
            pair.append(d)
            result.setdefault(tag,dict(n_source=int(valid.sum()),drawings_folds=int(num.sum()),classes=len(np.unique(y[valid]))))[key]=pooled(d,y[valid])
        result[tag]['gap_sketch_minus_photo']={k:interval(pair[0][k]-pair[1][k],y[valid]) for k in ('same_patch_vs_fp','best_here_vs_fp','source_effect')}
    return result


@t.inference_mode()
def run(j):
    start=time.monotonic()
    q,g,sha,_=load_bank(j)
    _,files,gl,qs,y=paths('sketchy_'+j)
    _,L,Y,pi=labels(j)
    gl=gl.numpy()
    src,loc,wrong,alt=sources(files,qs,gl,y.numpy())
    folds,info=partition(j,files,gl,pi)
    print(j,'extension split',info,flush=True)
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
    # Select a patch only after all rankings and both sets of target AP have been locked.
    out={}
    for col,tag in enumerate(['all','200']):
        out[tag]=report(x,src,loc,wrong,alt,gl,aps,col)
        print(j,tag,[(k,[(m,round(out[tag]['all'][k][m][0],3)) for m in ('fp','same_patch','cross','wrong','best_here')]) for k in ('sketch','photo')],flush=True)
    save('patch_transfer',j,dict(inputs=sha,diagnostic_only=out,partition=info,kd_audit=kd,seed=42,bootstrap_by_class=10000,
        n_drawings=len(loc),n_source=len(src),seconds=time.monotonic()-start,workers=10,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
