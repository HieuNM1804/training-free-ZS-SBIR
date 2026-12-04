"""Construct one RGB-specific text contrast from an exact reflection of the sketch."""
import torch
from torch.nn.functional import normalize


def decode(scores, projected):
    values, ids = scores.topk(8, dim=-1)
    weights = (30*values).softmax(-1)
    query = normalize((weights[..., None]*projected[ids]).sum(-2), dim=-1)
    return query, ids, weights


def unit_difference(q, other):
    delta = q-other
    length = delta.norm(dim=-1,keepdim=True)
    return torch.where(length > 1e-9, delta/length.clamp_min(1e-9), q)


def foil_ids(support, alternatives):
    """Nine ordered choices per photo suffice to exclude exactly eight sketch nouns."""
    if alternatives.shape[1] != support.shape[1]+1:
        raise ValueError("Supply one more distinct choice than the sketch support size")
    allowed = torch.ones((len(support),int(max(int(alternatives.max()),int(support.max())))+1),
                         device=support.device,dtype=torch.bool)
    allowed.scatter_(1,support,False)
    possibilities=allowed[:,alternatives]
    assert possibilities.any(-1).all()
    position=possibilities.to(torch.uint8).argmax(-1)
    return alternatives.expand(len(support),-1,-1).gather(2,position[:,:,None]).squeeze(2)


def reflected_logits(u, anchors, unit_anchors, gram, interpretation):
    raw=u@anchors.T
    x=(u*interpretation).sum(-1,keepdim=True)
    y=u@unit_anchors.T
    rho=(interpretation@unit_anchors.T).clamp(-1,1)
    description=interpretation@anchors.T
    gap=1-rho
    factor=torch.where(gap>1e-12,(x-y)/gap.clamp_min(1e-12),0.)
    switched=raw[:,None,:] - factor[:,:,None]*(description[:,None,:]-gram)
    # Conditional reflection of the rest of the source state after exchanging the two scores.
    determinant=1-rho.square()
    first=(y-rho*x)/determinant.clamp_min(1e-12)
    second=(x-rho*y)/determinant.clamp_min(1e-12)
    in_plane=first[:,:,None]*description[:,None,:]+second[:,:,None]*gram
    sham=torch.where(determinant[:,:,None]>1e-12,2*in_plane-switched,switched)
    return switched,sham


def text_directions(u, anchors, unit_anchors, gram, projected, with_sham):
    original, ids, weight=decode(u@anchors.T,projected)
    interpretation=normalize((weight[:,:,None]*unit_anchors[ids]).sum(1),dim=-1)
    switched,sham_scores=reflected_logits(u,anchors,unit_anchors,gram,interpretation)
    other,_,_=decode(switched,projected)
    query=original[:,None,:]
    noun=normalize(projected,dim=-1)[None,:,:]
    dynamic=unit_difference(query,other)
    static=unit_difference(query,noun)
    radial=(query*dynamic).sum(-1,keepdim=True).clamp(-1,1)
    tangent=noun-(noun*query).sum(-1,keepdim=True)*query
    matched=radial*query-(1-radial.square()).clamp_min(0).sqrt()*normalize(tangent,dim=-1)
    matched=torch.where(tangent.norm(dim=-1,keepdim=True)>1e-9,matched,query)
    result=dict(reflected=dynamic.float(),static=static.float(),angle_static=matched.float())
    if with_sham:
        sham,_,_=decode(sham_scores,projected)
        result["sham"]=unit_difference(query,sham).float()
    return original.float(),ids,result
