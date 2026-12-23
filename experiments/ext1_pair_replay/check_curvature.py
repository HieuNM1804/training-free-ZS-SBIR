"""CPU unit test of bracketing invariance, including monotone curvature and exact ties."""
from pathlib import Path
import torch,ast

def load_func(filename,name):
    s=Path(__file__).with_name(filename).read_text();ns={'torch':torch}
    node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),filename,'exec'),ns)
    return ns[name]

def check():
    bracket=load_func('head_pairs.py','bracket');collect=load_func('channel.py','collect')
    for dtype in (torch.float32,torch.float64):
        t=torch.arange(1,129,dtype=dtype)/160
        x=torch.stack((t,t-1/65536,t+1/32768,t-1/1024),1)
        x[:16,1]=t[:16];x[16:32,2]=t[16:32]
        truth=torch.zeros_like(x,dtype=torch.bool);truth[:,0]=True
        z=torch.stack([x,x*x,x.sqrt(),-x],2);b=bracket(x,truth)
        out=collect(b,z,x);assert torch.equal(out[:,:,0],torch.ones_like(out[:,:,0]))
        assert (out[:,:,9:13]==.5).all()
        if dtype==torch.float64:assert (out[32:,:,6]==0).all() and (out[32:,:,7]==1).all()
    print('256 bracketing tests OK')
    for seed in range(16):
        gen=torch.Generator().manual_seed(seed)
        m=torch.randn(4,49,32,generator=gen,dtype=torch.double)
        f=m.sum(1);x=m.transpose(1,2)@m
        h=lambda u:u.sign()*u.abs().sqrt()
        def separate(a,b):
            r=a.diagonal(dim1=1,dim2=2).sqrt();w=b.diagonal(dim1=1,dim2=2).sqrt()
            z=b/w[:,:,None]/w[:,None,:]
            return r.sqrt()[:,:,None]*h(z)*r.sqrt()[:,None,:]
        A=h(x);d=A.diagonal(dim1=1,dim2=2).sqrt();u=h(f);v=d*u.sign();t=u.abs()/d;g=f[:,:,None]*f[:,None,:]
        for i,a in enumerate([g,x]):
            for j,b in enumerate([g,x]):
                ref=separate(a,b)
                value=[u[:,:,None]*u[:,None,:],A*t[:,:,None]*t[:,None,:],v[:,:,None]*v[:,None,:],A][2*i+j]
                torch.testing.assert_close(value,ref,atol=2e-12,rtol=2e-12)
    print('256 channel factorizations OK')
if __name__=='__main__':check()
