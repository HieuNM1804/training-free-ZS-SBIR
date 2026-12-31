import numpy as np, hashlib
from pathlib import Path

def weights(x,k):
    threshold=np.partition(x,-k,axis=1)[:,-k,None]
    more=x>threshold; equal=x==threshold
    q=more+equal*((k-more.sum(1,keepdims=True))/equal.sum(1,keepdims=True))
    assert np.allclose(q.sum(1),k) and q.min()>=0 and q.max()<=1
    return q

def analyze(path,ref):
    j=ref['split'];assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['sha256']
    z=np.load(path,allow_pickle=False);ap=z['ap'].astype(float);fp=ap[:,0];p=ap[:,1:];n=len(p)
    a,b,c,d,h,t,u=z['x'].transpose(1,0,2).astype(float);assert n==int(ref['N']) and np.isfinite(ap).all()
    dist=abs(np.indices((7,7)).reshape(2,49)-3).max(0);s=np.sort(p,axis=1)[:,::-1];top=weights(p,3);next3=weights(p,6)-top
    seq=[weights(p,1),weights(p,2)-weights(p,1),top-weights(p,2)]
    assert np.allclose((top*p).sum(1),s[:,:3].sum(1))
    for k in range(3):assert np.allclose((seq[k]*p).sum(1),s[:,k])
    D={'ink':b>=.001,'center9':dist<=1,'inner25':dist<=2,'rim':dist==3,'head_first':t>0,'head_top5':h>0,'no_head_first':t==0,'blank':b<.001}
    for name,f in [('att',a),('cos',c),('norm',d),('ink',b)]:
        for k in [1,3,5,12,24]:D[name+str(k)]=weights(f,k)
    scores=[];desc=[];means=[]
    for group,keep in [('all',np.ones(n,bool)),('no_cut_tie',s[:,2]>s[:,3]),('gain10',s[:,0]-fp>=10),('all_beat',s[:,2]>fp)]:
        avg=lambda x:float(x[keep].mean())
        y=s[:,:3].mean(1)
        scores.append([j,group,int(keep.sum()),avg(fp),avg(y),avg(y-fp),avg((s[:,:3]>fp[:,None]).mean(1)),avg(s[:,2]>fp),int(((s[:,2]==s[:,3])&keep).sum())])
        for name,f in D.items():
            w=np.broadcast_to(f,p.shape);q=(top*w).sum(1)
            per=lambda Z:avg((Z*w).sum(1))
            desc.append([j,group,name,avg(q)/3,per(1-top)/46,per(next3)/3,avg(q)/avg(w.sum(1)),*map(per,seq)])
        for name,f in [('ink',b),('att',a),('cos',c),('norm',d),('head5',h),('head1',t),('hidden',u)]:
            per=lambda Z:avg((Z*f).sum(1))
            means.append([j,group,name,per(top)/3,per(1-top)/46,per(next3)/3,*map(per,seq)])
    pairs=[];classes,g=np.unique(z['y'],return_inverse=True);k=len(classes)
    W=np.random.default_rng(42).multinomial(k,np.full(k,1/k),10000);den=W@np.bincount(g)
    # Uniformly break ties in AP. Exchanging equally ranked patches cancels their signed feature comparisons.
    for key,f in [('att',a),('cos',c),('norm',d),('ink',b),('heads_top5',h),('heads_first',t),('central',np.broadcast_to(-dist,p.shape))]:
        au=[]
        for start in range(0,n,256):
            sl=slice(start,start+256);m=f[sl];pair=top[sl,:,None]*next3[sl,None,:];obs=(m[:,:,None]>m[:,None,:])+.5*(m[:,:,None]==m[:,None,:]);au.extend((pair*obs).sum((1,2))/9)
        sums=np.bincount(g,weights=au);lo,hi=np.quantile((W@sums)/den,[.025,.975]);pairs.append([j,key,float(np.mean(au)),float(lo),float(hi),int((sums>np.bincount(g)*.5).sum()),k])
    return scores,desc,means,pairs
