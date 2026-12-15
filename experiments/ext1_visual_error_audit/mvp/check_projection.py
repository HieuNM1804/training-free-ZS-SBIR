"""Independent forward checks for the projection, including ties and blank input."""
import torch
from experiments.ext1_visual_error_audit.mvp.support_limit import limited


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    a=torch.randn(256,12,49).softmax(-1)
    e=torch.randn(256,49).softmax(-1)
    a[0]=1/49
    a[1]=1/49
    e[1].zero_()
    e[1,:3]=1
    e[2].zero_()
    e[3].zero_()
    e[3,0]=1
    w,d=limited(a,e)
    torch.testing.assert_close(w[2],a[2])
    torch.testing.assert_close(w.mean(1).sum(-1),torch.ones(256))
    m=a.double().mean(1)
    m=m/m.sum(-1,keepdim=True)
    target=d[:,2:3]
    lo=torch.zeros_like(target)
    hi=m.max(1,keepdim=True).values
    for _ in range(75):
     mid=(lo+hi)/2
     z=(m-mid).clamp_min(0)
     change=z.sum(1,keepdim=True)**2>target*z.square().sum(1,keepdim=True)
     lo,hi=torch.where(change,mid,lo),torch.where(change,hi,mid)
    z=(m-lo).clamp_min(0)
    p=z/z.sum(1,keepdim=True)
    torch.testing.assert_close(w.double().mean(1)[2:],p[2:],atol=1e-6,rtol=0)
    print("256 projection checks passed")


if __name__ == "__main__":
    verify()
