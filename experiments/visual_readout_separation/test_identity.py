"""Algebraic checks only. Use no inputs, gallery or checkpoint."""
import torch as t
from paths import leakage, restore_scale, center
import torch.nn.functional as F

def main():
    t.manual_seed(42)
    t.set_default_dtype(t.float64)
    err=[]
    def same(a,b):
        t.testing.assert_close(a,b,rtol=0,atol=1e-11)
        err.append((a-b).abs().max().item())
    for n,p,e in [(1,49,768),(4,17,96),(3,49,64)]:
        x,m=t.randn(2,n,p,e)
        gamma,beta=t.randn(2,e)
        inv=(center(x).square().mean(-1,keepdim=True)+1e-5).rsqrt()
        z=F.layer_norm(x,(e,),gamma,beta)
        d=leakage(m,inv,gamma)
        w=t.randn(12,e)/e**.5
        base=F.linear(z,w).transpose(1,2)
        alt=F.linear(z-d,w).transpose(1,2)
        outer=F.linear(center(m.mean(1))*gamma,w).unsqueeze(-1)*center(inv.transpose(1,2))
        same(base-alt,outer)
        same(alt.softmax(-1),F.linear(center(x-m.mean(1,True))*inv*gamma,w).transpose(1,2).softmax(-1))
        same(leakage(m,t.ones_like(inv),gamma),t.zeros_like(m))
        same(leakage(m-m.mean(1,True),inv,gamma),t.zeros_like(m))
        same(leakage(m+t.randn(n,p,1),inv,gamma),d)
        same(restore_scale(base,alt).norm(dim=-1),center(base).norm(dim=-1))
        same(restore_scale(base,t.zeros_like(base)),center(base))
        same(center(alt).argsort(-1),restore_scale(base,alt).argsort(-1))
        u=t.randperm(p)
        same(leakage(m[:,u],inv[:,u],gamma),d[:,u])
        same(d.mean(1),t.zeros_like(d[:,0]))
        assert t.linalg.matrix_rank(outer).max()<=1
    print('identities',len(err),'largest abs error',max(err))

if __name__=='__main__':main()
