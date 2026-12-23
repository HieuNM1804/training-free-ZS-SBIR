from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import metric
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();t.set_num_threads(2)
    g=t.from_numpy(r['g']);src=t.from_numpy(r['s']).long();y=g[src];drawn=t.zeros_like(g,dtype=t.bool);drawn[src]=True;q=c['q'].cuda()
    from .role_b1spectrum import swap_order,inv,pv
    lab=g;ref=r;which=int(k=='N');g=c['g'].cuda()
    Q,F = c['W'].cuda()
    model = pv.rebuild(*c['W'])
    A = model.output_atoms
    b = inv.source(model,q).softmax(1)
    w = (100*(q@Q.T)).softmax(1).double()
    rg = g.double()@A.T
    rw = (100*(g@F.T)).softmax(1).double()
    query = swap_order(b,w)
    gallery = swap_order(rg,rw)
    res=[]
    for i,prob in enumerate(query):
        raw=prob@A
        for j in range(2*which,2*which+2):
            if j==0:
                X=pv.query(model,q,601,30.) if i==0 else normalize(raw,dim=1).float();R=g
            else:
                X=(prob/raw.norm(dim=1,keepdim=True) if j==2 else prob).float();R=gallery[j].float()
            res.append(measure(X,R,y,lab,src,drawn))
            print(i,j,res[-1].mean(0),flush=True)
    if which:
        D,T=c['N'].cuda()
        X=(100*(q@D.T)).softmax(1);R=(100*(g@T.T)).softmax(1)
        res.append(measure(X,R,y,lab,src,drawn))
        print('Z',res[-1].mean(0),flush=True)
    name='role_'+k.lower()+'gaprun'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())

def measure(X,R,y,lab,src,drawn):
    z=[]
    for i,h in enumerate(X.split(64)):
        sl=slice(i*64,i*64+len(h));s=(h@R.T).cpu()
        m=metric.evaluate.batched_metrics(s,y[sl],lab,0,100)
        ids=((s+1.)*.5).clamp(min=t.finfo(s.dtype).eps,max=1.).topk(len(lab),dim=1,sorted=True).indices
        hits=lab[ids]==y[sl,None];a=hits.cumsum(1);r=t.arange(1,len(lab)+1)
        pre=a/r;neg=r-a;N=neg[:,-1].double();own=src[sl,None]
        assert t.equal(m[:,0],(pre*hits).sum(1)/hits.sum(1))
        pos=(hits&drawn[ids]).nonzero()[:,1].reshape(len(h),100)
        target=ids.gather(1,pos).eq(own).nonzero()[:,1,None]
        def pair(x):
            v=x.gather(1,pos).double();w=v.gather(1,target).flatten()
            return [w,(v.sum(1)-w)/99]
        k=neg.gather(1,pos);k0=k.gather(1,target)
        win=(99-target.flatten()).double()/99
        sep=((k>k0).sum(1)+.5*((k==k0).sum(1)-1))/99
        inside=((k==k0).sum(1)-1)/99
        z.append(t.stack([*m.T,win,sep,inside,*pair(neg),*pair(neg==0),*pair(pre),*pair(1.-neg/N[:,None])],1))
    return t.cat(z).numpy()
if __name__=='__main__':run('B')
