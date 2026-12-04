"""Read noun identities supported by the part of a sketch beyond its existing noun scores."""
import torch
from torch.nn.functional import normalize


def frame(u, coarse_atoms, ids=None):
    logits=u@coarse_atoms.T
    if ids is None:
        values,ids=logits.topk(8)
    else:
        values=logits.gather(1,ids)
    matrix=coarse_atoms[ids]
    basis,singular,_=torch.linalg.svd(matrix.mT.contiguous(),full_matrices=False)
    basis=basis*(singular>singular[:,:1]*matrix.size(-1)*torch.finfo(u.dtype).eps)[:,None]
    visible=project(u,basis)
    return ids,values,basis,visible,u-visible


def project(x,basis):
    return ((x[:,None]@basis)@basis.mT).squeeze(1)


def readout(u,context,coarse_ids,coarse_logits,fine,rule):
    fine_score=u@fine.T
    cutoff=coarse_logits.amin(1,keepdim=True)
    if rule=='flat':
        allowed=fine_score>cutoff
    else:
        implied=context@fine.T
        if rule=='residual':
            allowed=(fine_score>cutoff)&(implied<=cutoff)
        elif rule=='context':
            allowed=(fine_score>cutoff)&(implied>cutoff)
        else:
            raise ValueError(rule)
    top,indices=fine_score.masked_fill(~allowed,-torch.inf).topk(8)
    values,order=torch.cat((coarse_logits,top),1).topk(8)
    words=torch.cat((coarse_ids,indices+601),1).gather(1,order)
    return words,(30*values).softmax(1)


def synthesize(base,targets,ids,weights):
    mixture=(targets[ids]*weights[:,:,None]).sum(1)
    output=((mixture@base.output_basis)*base.output_scale)@base.output_basis.T
    return normalize(output,dim=-1).float()


def replace_words(ids,ranking):
    fine=ids>=601
    ordinal=fine.cumsum(1)-1
    replacement=ranking.gather(1,ordinal.clamp_min(0))+601
    result=torch.where(fine,replacement,ids)
    assert (result>=601).equal(fine) and result[~fine].equal(ids[~fine])
    return result


def methods(base,bank,u):
    coarse,logits,basis,ctx,res=frame(u,base.atoms)
    selections={'baseline':(coarse,(30*logits).softmax(1))}
    for rule in ('residual','flat','context'):
        selections[rule]=readout(u,ctx,coarse,logits,bank['fine'],rule)
    ids,weights=selections['residual']
    for label,source in (('matched_flat',u),('matched_context',ctx),('matched_reversed',ctx-res)):
        best=(source@bank['fine'].T).topk(8).indices
        selections[label]=(replace_words(ids,best),weights)
    component_error=float((res[:,None]@base.atoms[coarse].mT).abs().max())
    norm_error=float(((ctx-res).norm(dim=1)-u.norm(dim=1)).abs().max())
    assert max(component_error,norm_error)<1e-10
    outputs={name:synthesize(base,bank['target'],terms,w) for name,(terms,w) in selections.items()}
    return outputs,{name:s[0] for name,s in selections.items()},weights,{'logit_error':component_error,'reflected_norm_error':norm_error}


def exchange(u,other,basis,ctx,res):
    other_ctx=project(other,basis)
    other_res=other-other_ctx
    assert (other_ctx.norm(dim=1)>1e-12).all() and (other_res.norm(dim=1)>1e-12).all()
    substituted_visible=normalize(other_ctx,dim=-1)*ctx.norm(dim=1,keepdim=True)
    substituted_hidden=normalize(other_res,dim=-1)*res.norm(dim=1,keepdim=True)
    conditions={'residual':(ctx+substituted_hidden,ctx),'visible':(substituted_visible+res,substituted_visible),
                'both':(substituted_visible+substituted_hidden,substituted_visible)}
    assert all(float((x.norm(dim=1)-u.norm(dim=1)).abs().max())<2e-10 for x,_ in conditions.values())
    return conditions
