import torch

from tf_sbir.key_origin_controls import routes


def test_simultaneous_key_translation_changes_norm_without_changing_the_attention():
    torch.manual_seed(42)
    k = torch.randn(7,12,32,dtype=torch.float64)
    q = torch.randn(7,32,dtype=torch.float64)
    a,x = routes(q,k,.2)
    b,y = routes(q,k-2*k[:,1:].mean(1,keepdim=True),.2)
    torch.testing.assert_close(a[:,[0,6,8,9,10]],b[:,[0,6,8,9,10]])
    torch.testing.assert_close(x[:,2],y[:,0])
    torch.testing.assert_close(a[:,7],b[:,5])
    assert not torch.allclose(a[:,5],b[:,5])
    assert x[:,9:].max()<1e-12


def test_logits_add_before_softmax_and_norm_controls_preserve_spread():
    torch.manual_seed(42)
    k = torch.randn(7,12,32,dtype=torch.float64)
    q = torch.randn(7,32,dtype=torch.float64)
    a,x = routes(q,k,.25)
    torch.testing.assert_close(a[:,1]+a[:,2],a[:,0])
    torch.testing.assert_close(a[:,9]+a[:,10],a[:,0])
    for i in range(5,9):
        torch.testing.assert_close(a[:,i].norm(dim=-1),a[:,0].norm(dim=-1))
    torch.testing.assert_close(a[:,0].softmax(-1),(.25*(q[:,None]*k[:,1:]).sum(-1)).softmax(-1))
    z,t = routes(q[:1],k[:1],.25)
    torch.testing.assert_close(z,a[:1])
    torch.testing.assert_close(t,x[:1])
