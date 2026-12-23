"""Factorial replay of patch mass in the two domains. No label during extraction."""
from .mass import io,freeze,torch,np,conditional,normalize,signed_root,metric
from . import mass

def encode(V,A,op,ij,scale,divide):
    Z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op)
    b=A.mean(1) if divide else torch.ones_like(A[:,0])
    C=conditional(Z,b)
    return normalize(signed_root(C[:,ij[0],ij[1]])*scale).float()

def extract(role,ij,scale,choices):
    v,o,op,meta=freeze.cached(role);op={k:t.double() for k,t in op.items()}
    for start in range(0,len(v),64):
        sl=slice(start,start+64);V=v[sl].cuda().double();A=o['attention'][sl].cuda().double()
        for h in choices:
            z=encode(V,A,op,ij,scale,h)
            if start==0:
                torch.testing.assert_close(z[:1],encode(V[:1],A[:1],op,ij,scale,h),rtol=1e-6,atol=1e-7)
            yield start,h,z,meta['sha256']

@torch.inference_mode()
def run():
    io.setup();ij=torch.triu_indices(512,512,device='cuda')
    scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    _,gl,src=io.labels();y=gl[src];assert len(y)==14179 and len(gl)==17100
    out=torch.full((2,2,len(y),2),float('nan'))
    bank=torch.empty((len(gl),len(scale)),dtype=torch.float32,device='cuda')
    for col in (0,1):
        for l,_,z,photo in extract('photo',ij,scale,[col]):
            bank[l:l+len(z)]=z
        assert l+len(z)==len(gl)
        for l,row,q,sketch in extract('sketch',ij,scale,[0,1]):
            s=(q@bank.T).cpu();sl=slice(l,l+len(s))
            out[row,col,sl]=metric.evaluate.batched_metrics(s,y[sl],gl,0,100)
            if row==1 and l%4096==0:print('photo mode',col,'start',l,flush=True)
        print('means',col,out[:,col].double().mean(1)*100,flush=True)
    assert torch.isfinite(out).all()
    np.savez_compressed(io.OUT/'mass_swap.npz',ap=out.numpy(),y=y.numpy(),code=io.sha(__file__),source=io.sha(mass.__file__),photo=photo,sketch=sketch,gpu=torch.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))

if __name__=='__main__':run()
