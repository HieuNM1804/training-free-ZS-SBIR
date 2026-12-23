"""Does the single tangent carry retrieval away from the local bracket?"""
from .radial import io,torch,np,metric
from . import native_ties as nt,role_boundary as rb

def vectors(q,R):
    q=q.double();q=q/q.norm(dim=1,keepdim=True)
    d=rb.tangent(R[:,None],q)[:,0]
    h=R.double();v=(h.mT@(h@q[:,:,None])).squeeze(2)
    v=v/v.norm(dim=1,keepdim=True)
    return torch.stack([q,v,d],1).float()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    axes=io.OUT/'redraw_contrast.npz';raw=np.load(axes)
    path=io.META/'redraw_contrast_q.pt';assert io.sha(path)==raw['features']
    H=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    q=c['q'].cuda();g=c['g'].cuda();Q=[]
    for i in range(0,len(q),64):
        X=H['R'][i:i+64,0].cuda();Y=q[i:i+64];U=vectors(Y,X)
        if i%2048==0:torch.testing.assert_close(U[:1],vectors(Y[:1],X[:1]),rtol=1e-5,atol=1e-6)
        Q.append(U)
    Q=torch.cat(Q);Q[:,0]=q
    gl=torch.from_numpy(r['g']);s=torch.from_numpy(r['s']);label=gl[s];out=[]
    for i in range(0,len(q),64):
        a=slice(i,i+64);row=[]
        for k in range(Q.size(1)):
            S=Q[a,k].contiguous()@g.T
            val=metric.evaluate.batched_metrics(S.cpu(),label[a],gl,0,100)
            if i%4096==0:
                check=metric.metrics.evaluate_batch(list(zip(S.cpu(),label[a],strict=True)),gl,0,100)
                torch.testing.assert_close(val,check,atol=1e-6,rtol=0)
            row.append(val)
        if i%4096==0:print(i,flush=True)
        out.append(torch.stack(row,1))
    X=torch.cat(out).double().numpy();print('means',X.mean(0))
    np.savez_compressed(io.OUT/'role_tangent.npz',x=X,y=label.numpy(),code=io.sha(__file__),nt=io.sha(nt.__file__),rb=io.sha(rb.__file__),axes=io.sha(axes),ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
