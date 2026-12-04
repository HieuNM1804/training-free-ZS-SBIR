import torch
from torch.nn.functional import normalize

from contrast import decode, foil_ids, reflected_logits, text_directions


def test_exact_source_interchange_and_target_angle():
    gen=torch.Generator().manual_seed(671)
    draw=lambda shape:torch.randn(shape,generator=gen,dtype=torch.float64)
    anchors=normalize(draw((31,17)))
    output=draw((31,17))
    u=normalize(draw((3,17)))
    q,idx,weight=decode(u@anchors.T,output)
    a=normalize((weight[:,:,None]*anchors[idx]).sum(1))
    gram=anchors@anchors.T
    scores,sham=reflected_logits(u,anchors,anchors,gram,a)
    _,_,out=text_directions(u,anchors,anchors,gram,output,True)
    for b in range(3):
        for j in (0,9,23):
            v=normalize((a[b]-anchors[j])[None])[0]
            switched=u[b]-2*(u[b]@v)*v
            torch.testing.assert_close(switched@a[b],u[b]@anchors[j])
            torch.testing.assert_close(switched@anchors[j],u[b]@a[b])
            torch.testing.assert_close(scores[b,j],switched@anchors.T)
            plane=torch.stack((a[b],anchors[j]))
            in_plane=switched@torch.linalg.pinv(plane)@plane
            alternate=2*in_plane-switched
            torch.testing.assert_close(sham[b,j],alternate@anchors.T)
            torch.testing.assert_close(alternate.norm(),u[b].norm())
    torch.testing.assert_close((q[:,None]*out["reflected"]).sum(-1),(q[:,None]*out["angle_static"]).sum(-1))


def test_ninth_photo_choice_and_block_independence():
    support=torch.tensor([[0,1,2,3,4,5,6,7],[1,2,3,4,5,6,7,8]])
    alternatives=torch.tensor([[0,1,2,3,4,5,6,7,8],[4,2,0,8,1,5,6,7,3]])
    result=foil_ids(support,alternatives)
    assert result.tolist()==[[8,8],[0,0]]
    assert result[:1,1:].equal(foil_ids(support[:1],alternatives[1:]))
