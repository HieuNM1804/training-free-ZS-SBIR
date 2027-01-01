"""Post-hoc matched comparisons. These do not fit or select a threshold."""
from cond_grade import load_base,interval,measure
from allpatch import Images,paths,data
from selcore import init,save
from cr_ballot import wait_for,file_hash
from torch.nn.functional import normalize as unit
import cv2
import numpy as np
import torch as t
import hashlib


class Distance(Images):
    def __getitem__(self,i):
        rgb=super().__getitem__(i).numpy()
        space=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)>=128
        d=cv2.distanceTransform(space.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        if space.all():d.fill(224.)
        return t.tensor(d.reshape(7,32,7,32).mean((1,3)).ravel()),t.from_numpy(rgb)


def info(x,y):
    if not len(x):return None
    return dict(n=len(x),classes=len(np.unique(y)),ci=interval(x,y))


def paired(w,mass,dist,y,p,sim):
    radius=np.sum((np.indices((7,7))-3)**2,axis=0).ravel()
    a,b=np.triu_indices(49,1)
    use=radius[a]==radius[b]
    a,b=a[use],b[use]
    diff=w[:,a]-w[:,b]
    active=(mass[:,a]==0)&(mass[:,b]==0)&(abs(diff)>=.1)
    i,k=np.where(active)
    x=np.where(diff[i,k]>0,a[k],b[k])
    z=np.where(diff[i,k]>0,b[k],a[k])
    neigh=t.nn.functional.avg_pool2d(t.from_numpy(mass.astype(float)).reshape(-1,1,7,7),3,1,1).view(-1,49).numpy()
    better=lambda s:s[i,x]-s[i,z]
    delta=better(p)
    dm,ds=better(dist),better(sim)
    near=abs(dm)<=4
    like=abs(ds)<=.02
    result={}
    for lab,mask in [('any',np.ones(len(i),bool)),('distance',near),('cos',like),
                     ('both',near&like),('further',dm>0),('farther_fp',ds<0)]:
        rows=i[mask]
        n=np.bincount(rows,minlength=len(y))
        keep=n>0
        def reduce(v):
            b=np.bincount(rows,weights=v[mask],minlength=len(y))
            return info(b[keep]/n[keep],y[keep])
        stats=dict(pairs=len(rows),effect=reduce(delta))
        for name,v in [('enclosed',np.ones_like(dm)),('near',-dm),('ink',better(neigh)),('fp',ds)]:
            stats[name]=reduce(50+50*np.sign(delta)*np.sign(v))
        result[lab]=stats
    return result


@t.inference_mode()
def run(j):
    enc=wait_for('enclosure',j)
    cc=wait_for('cond_encode',j)
    old=wait_for('cond_grade',j)
    for name,h in [(f'enclose{j}.npz',enc['sha']),(f'cond_ink{j}.npy',cc['ink']),(f'cond_rows{j}.npz',old['sha'])]:
        assert file_hash(name)==h
    V,m=load_base(j)
    _,_,L,files,Y=paths('sketchy_'+j)
    y=Y.numpy()
    d=np.load(f'enclose{j}.npz')
    r=np.load(f'cond_rows{j}.npz')
    assert np.array_equal(y,r['y'])
    mass=np.load(f'cond_ink{j}.npy')
    w=d['w']
    h=hashlib.sha256()
    dist=[]
    for x,rgb in data.threaded_batches(Distance(files),128,10,False):
        h.update(memoryview(rgb.numpy()).cast('B'))
        dist.append(x)
    assert h.hexdigest()==enc['rgb']
    dist=t.cat(dist).numpy()
    p=r['ap'][:,3]
    pairs=paired(w,mass,dist,y,p,r['sim'])
    wins=p.max(1)>np.where(mass>0,p,-np.inf).max(1)
    inside=(mass==0)&(w>.1)
    both=wins&((p==p.max(1,keepdims=True))&inside).any(1)
    out=dict(device=t.cuda.get_device_name(),n=len(y),has_blank_inside=int(inside.any(1).sum()),
             blank_wins=int(wins.sum()),inside_win=int(both.sum()),pairs=pairs)
    z=t.stack([V[:,0].cuda(),t.tensor(d['v'][:,0],device='cuda')],1)
    gl=L.cuda()
    vals=[]
    for i in range(0,len(V),512):
        x=z[i:i+512]
        sel=(unit(x-m.mu,dim=-1)@m.H.T).topk(200,2).indices
        s=t.cat([x@m.G.T,m.H[sel].mean(2)@m.H.T],1)
        vals.append(measure(s,gl,Y[i:i+512].cuda(),j)[:,:,0].cpu())
    scores=t.cat(vals).double().numpy()
    out['area']=[]
    levels=w.mean(1)
    for lo,hi in [(0,.05),(.05,.15),(.15,.30),(.30,1.01)]:
        yes=(levels>=lo)&(levels<hi)
        a,b,c,u=scores[yes].T
        out['area'].append(dict(low=lo,direct=info(b-a,y[yes]),qe=info(u-c,y[yes])))
    assert sum((k['qe'] or {}).get('n',0) for k in out['area'])==len(y)
    print(j,len(y),out['has_blank_inside'],out['blank_wins'],out['inside_win'],
          {k:(v['pairs'],(v['enclosed'] or {}).get('ci')) for k,v in pairs.items()})
    save('enclosure_check',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
