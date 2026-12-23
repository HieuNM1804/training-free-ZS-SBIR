"""Independent algebra checks of rank changes from projecting away the global CLS direction."""
import torch
from pathlib import Path
import ast

def isolated_energy():
    # Import only the pure algebra, avoiding Kaggle-only CuPy operators in upstream modules.
    p=Path(__file__).with_name("role_null.py")
    funcs=[u for u in ast.parse(p.read_text(encoding="utf8")).body if isinstance(u,ast.FunctionDef) and u.name=="energy"]
    assert len(funcs)==1
    ns={"torch":torch}
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(p),"exec"),ns)
    return ns["energy"]

def check():
    torch.set_num_threads(1)
    energy=isolated_energy()
    rng=torch.Generator().manual_seed(42)
    def sample(*shape):
        return torch.randn(*shape,dtype=torch.double,generator=rng)
    for n in (1,3,16):
        R=sample(n,49,512);A=torch.linalg.qr(sample(n,512,2))[0].mT
        G=torch.nn.functional.normalize(sample(512,29),dim=0)
        Y,err=energy(R,A,G)
        assert Y.shape==(n,11,29) and err<1.e-10
        F=R/R.norm(dim=(1,2),keepdim=True)
        for i in range(n):
            M=F[i].mT@F[i]
            for j,(a,b,c) in enumerate([(1,6,7),(8,9,10)],1):
                Z=A[i,:j].T@A[i,:j]
                P=torch.eye(512,dtype=torch.double)-Z
                U=P@G
                X=512*torch.diagonal(U.T@M@U)
                L=U.square().sum(0)
                for x,t in ((X,a),(L,b),(X/L,c)):
                    torch.testing.assert_close(x,Y[i,t],rtol=1.e-11,atol=1.e-12)
                if j==1:
                    S=512*torch.diagonal(G.T@Z@M@Z@G)
                    T=512*torch.diagonal(G.T@(Z@M@P+P@M@Z)@G)
                    for x,t in ((S,2),(T,3),(X+S,4),(X+T,5),(X+S+T,0)):
                        torch.testing.assert_close(x,Y[i,t],rtol=1.e-11,atol=1.e-12)
    print('Full 512x512 projector checks on 580 synthetic pairs OK.')
    # The direction-averaged null can invert CLS order for every distinct positive cosine.
    q=torch.tensor([1.,0.,0.],dtype=torch.double)
    proj=torch.eye(3,dtype=torch.double)-q[:,None]*q[None,:]
    u=torch.arange(1,1001,dtype=torch.double)/1001
    x=torch.stack([u,(1-u**2).sqrt(),torch.zeros_like(u)])
    assert ((q@x).diff()>0).all() and (((proj@x).square().sum(0)).diff()<0).all()
    print('Isotropic null reverses all 499500 orders at positive cosine.')
if __name__=='__main__':check()
