"""Measure conditional changes and balanced pair accuracy on fixed candidates."""
import numpy as np
import torch as t
from pathlib import Path
from selcore import init,save
from selindex import Index
from cr_ballot import wait_for,file_hash
from gallery import paths


def interval(d,y):
    u,ix=np.unique(y,return_inverse=True)
    w=np.random.default_rng(42).multinomial(len(u),np.full(len(u),1/len(u)),10000)
    b=np.bincount(ix,weights=d)
    n=np.bincount(ix)
    return [float(d.mean()),*np.quantile((w@b)/(w@n),[.025,.975]).tolist()]


def measure(scores,L,Y,j,k=200):
    cut=len(L) if j=='1' else k
    prec=100 if j=='1' else k
    ix=scores.argsort(dim=-1,descending=True,stable=True)[...,:cut]
    hit=(L[ix]==Y.reshape([len(Y)]+[1]*(scores.ndim-1))).float()
    cum=hit.cumsum(-1)
    ap=(hit*cum/t.arange(1,cut+1,device=scores.device)).sum(-1)*100/cum[...,-1].clamp_min(1)
    return t.stack((ap,cum[...,prec-1]*(100/prec)),dim=-1)


def describe(a,y):
    n,k,v,f=a.T
    return dict(means=a.mean(0).tolist(),key=interval(f-v,y),value=interval(f-k,y),
                key_base=interval(k-n,y),value_base=interval(v-n,y),
                interaction=interval(f-v-k+n,y),gap=interval(k-v,y))


def pairs(sim,ink,ap,signals,y):
    idx=np.argsort(-sim,axis=1,kind='stable')[:,:12]
    row=np.arange(len(y))[:,None]
    a,b=idx[:,:-1],idx[:,1:]
    adv=np.sign(ap[row,a]-ap[row,b])
    valid=ink[row,a]==ink[row,b]
    gaps=sim[row,a]-sim[row,b]
    out={}
    for name,arr in signals.items():
        sign=np.sign(arr[row,a]-arr[row,b])
        for tag,mask in [('same',valid),('close',valid&(gaps<=.01))]:
            # Pool within orientation then give both orientations equal weight.
            classes,ix=np.unique(y,return_inverse=True)
            w=np.random.default_rng(42).multinomial(len(classes),np.full(len(classes),1/len(classes)),10000)
            w=np.vstack([np.ones(len(classes)),w])
            rates=[]
            counts=[]
            for d in (1,-1):
                keep=mask&(sign==d)
                counts.append(int(keep.sum()))
                good=np.bincount(ix,weights=((50+50*d*adv)*keep).sum(1))
                count=np.bincount(ix,weights=keep.sum(1))
                rates.append((w@good)/(w@count))
            z=(rates[0]+rates[1])/2
            out[name+'_'+tag]=dict(pairs=counts,sketches=int(mask.any(1).sum()),near_far=[r[0] for r in rates],
                balanced=[z[0],*np.quantile(z[1:],[.025,.975])],mean_gap=float(gaps[mask].mean()))
    return out


def load_base(j):
    for f,log in [('ce_tokens','ce_tokens'),('photo','gallery_fp')]:
        assert file_hash(f+j+'.npy') in Path(log+'.log').read_text()
    V=t.from_numpy(np.load('ce_tokens'+j+'.npy',mmap_mode='c'))
    G=t.from_numpy(np.load('photo'+j+'.npy').T.copy()).cuda()
    return V,Index(G)


@t.inference_mode()
def run(j):
    meta=wait_for('cond_encode',j)
    V,m=load_base(j)
    assert file_hash(f'cond{j}.npy')==meta['scenarios']
    assert file_hash(f'cond_ink{j}.npy')==meta['ink']
    variants=t.from_numpy(np.load(f'cond{j}.npy',mmap_mode='c'))
    ink=np.load(f'cond_ink{j}.npy')>0
    labels=paths('sketchy_'+j)
    L,Y=labels[2].cuda(),labels[4].cuda()
    y=Y.cpu().numpy()
    hit=(L[None,:]==t.arange(int(L.max())+1,device=L.device)[:,None]).double()
    contrast=(hit/hit.sum(1,keepdim=True)-(1-hit)/(1-hit).sum(1,keepdim=True))@m.G.double()
    results=[]
    for start in range(0,len(y),48):
        sl=slice(start,start+48)
        x=V[sl].cuda()
        p=x[:,1:]
        f=x[:,0]
        chosen,_=m.choose(x)
        z=t.cat((variants[sl].cuda(),p[:,None]),dim=1)
        dep=1-(z[:,[2,1]]*p[:,None]).sum(-1)
        sim=(p*f[:,None]).sum(-1)
        # Only the evaluator below uses class information.
        marg=100*(z.double()*contrast[Y[sl],None,None]).sum(-1)
        ap=t.stack([measure(a@m.G.T,L,Y[sl],j)[...,0] for a in z.unbind(1)],dim=1)
        results.append([a.cpu() for a in (ap,marg,dep,sim,chosen)])
        if start%3072==0:print(j,start,len(y))
    ap,marg,dep,sim,idx=[t.cat(x).numpy().astype(float) for x in zip(*results)]
    row=np.arange(len(y))
    o=dict(device=t.cuda.get_device_name(),order=['00','10','01','11'])
    for kind,v in [('ap',ap),('margin',marg)]:
        stats={}
        for name,mask in [('drawn',ink),('white',~ink)]:
            keep=mask.any(1)
            means=(v[keep]*mask[keep,None]).sum(-1)/mask[keep].sum(1)[:,None]
            stats[name]=dict(n=int(keep.sum()),**describe(means,y[keep]))
        stats['previous']=describe(v[row,:,idx.astype(int)-1],y)
        o[kind]=stats
    o['pair']=pairs(sim,ink,ap[:,3],dict(key=dep[:,0],value=dep[:,1]),y)
    np.savez('cond_rows'+j+'.npz',ap=ap,marg=marg,dep=dep,sim=sim,idx=idx,y=y)
    o['sha']=file_hash('cond_rows'+j+'.npz')
    save('cond_grade',j,o)
    print(j,'AP',o['ap']['drawn']['means'],'pairs',[(k,v['balanced']) for k,v in o['pair'].items()])


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
