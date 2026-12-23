"""Small CPU checks of geometry, conditional interpolation, and assignment accounting."""
import numpy as np
import torch
from . import code_inverse, code_dominance, distinct_pair, event_pair, direction_layers
from .refine_descriptor import normalized_evidence

def check():
    torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(42)
    rng=np.random.default_rng(42)
    def rand(*dims):
        return torch.randn(*dims,dtype=torch.double,generator=generator)
    T=torch.nn.functional.normalize(rand(610,24),dim=1)
    x=torch.nn.functional.normalize(rand(15,24),dim=1)
    mu=rand(610).softmax(0)
    z=normalized_evidence(100*(x@T.T),mu)
    decoded,_,sv=code_inverse.decode(z,T,mu,610)
    torch.testing.assert_close(x,decoded,atol=1.e-11,rtol=0)
    assert sv.min()>0
    # Centered code recovery fails if a text direction is missing.
    deficient=T.clone(); deficient[:,-1]=1.
    assert torch.linalg.matrix_rank(deficient-deficient.mean(0))==23
    size=torch.from_numpy(rng.integers(1,5,size=100))
    index=torch.repeat_interleave(torch.arange(100),size)
    S=rand(len(index),100)
    shift=rand(len(index),1)+rand(1,100)
    torch.testing.assert_close(code_dominance.pair_matrix(S,index),code_dominance.pair_matrix(S+shift,index),atol=1.e-12,rtol=0)
    # Check the direction-layer fixed effects against a direct calculation over unordered sources.
    U=direction_layers.assignment(rand(len(index),100),index)
    V=direction_layers.assignment(S,index)
    actual=direction_layers.sample(V,[U],index).numpy()
    boundaries=np.r_[0,size.numpy().cumsum()]
    u=U.numpy();v=V.numpy();rows=[]
    for i in range(100):
        for j in range(i):
            a=slice(boundaries[i],boundaries[i+1]);b=slice(boundaries[j],boundaries[j+1])
            ref=u[a,b];y=v[a,b];p=ref.mean();r=y.mean()
            rows.append([r,p,p*(1-p),(ref*y).mean()-p*r,float(0<p<1)])
    np.testing.assert_allclose(actual,np.mean(rows,axis=0),atol=1.e-12,rtol=0)
    assert distinct_pair.check()<1.e-13
    # Test exact equal-score block as well as out-of-bracket and actual interpolation.
    z=torch.tensor([[1.,1.,3.,4.,1.,2.,5.,0.]],dtype=torch.double)
    p=torch.tensor([[1.,3.,8.,0.,4.,6.,0.,0.]],dtype=torch.double)
    neg=torch.arange(8)[None,:]<4
    t=event_pair.bracket(z,[p,torch.zeros_like(p)],neg,~neg)[0]
    np.testing.assert_allclose(t[[0,1,2,3,4,8,9]].numpy(),[4.,2.,.5,1.,1.25,1.25,1.],atol=1.e-12,rtol=0)
    print("Double reconstruction and deficient-rank control OK")
    print("All 4950 unordered source pairs match the weighted assignment formula")
    print("Score interpolation with ties, separable log shifts and implicit pair features OK")

if __name__=='__main__':check()
