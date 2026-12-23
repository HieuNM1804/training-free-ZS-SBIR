"""Per-photo intervention on a fixed ranked list. All selections are oracles."""
from .role_bleader import t,np,io,nt,metric,planes,os
from . import role_bleader as lead

def influence(s,e,hit,check):
    def scale(x):return ((x+1.)*.5).clamp(min=t.finfo(x.dtype).eps,max=1.)
    a,b=scale(s.cpu()),scale(e.cpu());vals,order=a.topk(a.size(1),1)
    z=hit.gather(1,order).cuda();old=vals.cuda();new=b.gather(1,order).cuda()
    n=a.size(1);i=t.arange(n,device=z.device)[None,:];r=i.double()+1
    c=z.cumsum(1).double();P=c[:,[-1]]
    def pref(x):return t.nn.functional.pad(x.cumsum(1),(1,0))
    less=(r*(r-1)).clamp_min(1)*P;more=r*(r+1)*P
    down_pos=pref(-c*(~z)/less);down_neg=pref(c*z/less)
    up_pos=pref((c+1)*(~z)/more);up_neg=pref(-c*z/more)
    out=[];error=0.;changed=0
    l=t.searchsorted(-old,-new);h=t.searchsorted(-old,-new,right=True)
    for best in (False,True):
        cut=t.where(z==best,l,h)
        dest=t.where(old==new,i,cut-(i<cut).long())
        def diff(d,u):
            return t.where(dest>i,d.gather(1,dest+1)-d[:,1:],u[:,:-1]-u.gather(1,dest))
        dx=t.where(z,diff(down_pos,up_pos),diff(down_neg,up_neg))
        if check:
            z0=z[0].cpu().numpy();dst=dest[0].cpu().numpy();change=dx[0].cpu().numpy()
            def ap(x):return np.sum(x*x.cumsum()/np.arange(1,n+1))/sum(x.astype(int))
            for mask in [z0,~z0]:
                for direction in [1,-1]:
                    cand=np.where(mask & ((dst-np.arange(n))*direction>0))[0]
                    for j in cand[:2]:
                        v=np.insert(np.delete(z0,j),dst[j],z0[j]);changed+=1
                        error=max(error,abs(ap(v)-ap(z0)-change[j]))
        out.append(t.zeros_like(dx).scatter_(1,order.cuda(),dx))
    assert error<1e-10 and (out[1]>=out[0]-1e-12).all()
    return t.stack(out),changed,error

@t.inference_mode()
def run(k):
    io.setup();t.set_num_threads(2);r,c=nt.cached();lab=t.from_numpy(r['g']);y=lab[r['s']]
    path=io.OUT/('role_'+k.lower()+'leader.npz');a=np.load(path);D={}
    assert a['code']==io.sha(lead.__file__)
    for h in ('BW' if k=='B' else 'N'):
        p,R,pre,Q,G,norm=planes(h,c,c['g'].cuda())
        val,idx=R.topk(2,1);u=idx[:,0];gap=val[:,0]-val[:,1]
        assert np.array_equal(a[h+'id'],idx.cpu().numpy())
        def batches():
            for i in range(0,len(y),64):
                sl=slice(i,i+64);s=Q[sl]@G.T
                e=(s+(1/p.size(1)-p[sl][:,u])*gap[None,:]/norm[sl]).float()
                yield i,sl,s,e
        effect=t.zeros(2,2,len(lab),device='cuda',dtype=t.double);tests=0;err=0.
        for i,sl,s,e in batches():
            hit=y[sl,None]==lab[None,:];dx,num,er=influence(s,e,hit,i%2048==0)
            tests+=num;err=max(err,er)
            for j,m in enumerate([~hit,hit]):effect[:,j]+=(dx*m.cuda()).sum(1)
        keep=effect.sum(1)>0
        print(h,tests,err,keep.sum(1).tolist(),flush=True)
        D[h+'effect']=effect.cpu().numpy();D[h+'test']=[tests,err];scores=[]
        for i,sl,s,e in batches():
            scores.append(t.stack([metric.evaluate.batched_metrics(t.where(m,e,s).cpu(),y[sl],lab,0,100) for m in keep]))
        D[h+'S']=t.cat(scores,1).numpy();print(h,D[h+'S'][:,:,0].astype(float).mean(1),flush=True)
        del p,R,pre,Q,G,norm
    np.savez_compressed(io.OUT/('role_'+k.lower()+'influence.npz'),code=io.sha(__file__),ref=io.sha(path),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
