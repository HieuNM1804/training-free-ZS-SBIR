from .role_b1inverse import io,t,np,metric,nt,pv,source
import os
@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();m=pv.rebuild(*c['W'])
    p=source(m,c['q'].cuda()).softmax(1);A=m.output_atoms
    u,s,_=t.linalg.svd(t.cat([A,t.ones_like(A[:,:1])],1),full_matrices=False)
    u=u[:,s>s[0]*1.e-12];z=(p@u)@u.T
    err=((p-z)@A).abs().max().item();assert err<1e-9
    f=100*(c['g'].cuda()@c['W'][1].cuda().T);w=f.softmax(1)
    b=t.cat([((a[:,:,None]-a[:,None,:]).sigmoid().sum(2)-.5)/600 for a in f.split(128)])
    assert (b.mean(1)-.5).abs().max()<1e-6
    g=t.from_numpy(r['g']);y=g[r['s']];out=[]
    for l in range(0,len(p),64):
        h=slice(l,l+64);rows=[]
        for X,Y in [(p,w),(z,w),(p,b),(z,b)]:
            v=(X[h].float()@Y.T).cpu()
            rows.append(t.cat([metric.evaluate.batched_metrics(v,y[h],g,i,k) for i,k in [(0,100),(200,200)]],1))
        out.append(t.stack(rows,1))
    x=t.cat(out).double();print(x.mean(0));a=t.zeros(25,4,4,dtype=t.double).index_add_(0,y.long(),x)
    np.savez_compressed(io.OUT/'role_foil.npz',sums=a.numpy(),rank=u.shape[1],err=err,null=(p-z).square().sum().item()/p.square().sum().item(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'])
if __name__=='__main__':run()
