"""Greedy public concepts maximizing mutual information with gallery identity."""
import torch

@torch.inference_mode()
def information_order(index,budget,pool=2048,temperature_scale=70.,selection_scale=70.):
    candidates=index.word_order[:min(pool,len(index.source))]
    logits=selection_scale*index.gallery_logits[:,candidates]
    affinity=(logits-logits.amax(1,keepdim=True)).clamp_min(-60).exp()
    logaffinity=affinity.log()
    selected=[0];values=affinity[:,[0]]
    normalizer=values.sum(1)
    entropy_term=(values*logaffinity[:,[0]]).sum(1)
    trace=[0.];errors=[];n=len(affinity)
    for _ in range(1,min(budget,len(candidates))):
        objectives=[]
        for lo in range(0,len(candidates),64):
            add=affinity[:,lo:lo+64]
            inverse=(normalizer[:,None]+add).reciprocal()
            old_mass=(inverse.T@values)/n
            new_mass=(add*inverse).mean(0)
            marginal=-(old_mass*old_mass.clamp_min(1e-30).log()).sum(1)-new_mass*new_mass.clamp_min(1e-30).log()
            conditional=(-inverse.log()-(entropy_term[:,None]+add*logaffinity[:,lo:lo+64])*inverse).mean(0)
            objectives.append(marginal-conditional)
        objective=torch.cat(objectives);objective[selected]=-torch.inf
        best=int(objective.argmax());predicted=float(objective[best]);selected.append(best)
        values=affinity[:,selected]
        normalizer=values.sum(1)
        entropy_term=(values*logaffinity[:,selected]).sum(1)
        probability=values/normalizer[:,None]
        mean=probability.mean(0)
        direct=-(mean*mean.clamp_min(1e-30).log()).sum()+(probability*probability.clamp_min(1e-30).log()).sum(1).mean()
        error=abs(float(direct)-predicted);errors.append(error)
        assert error<2e-5 and float(direct)>-1e-5
        trace.append(float(direct))
    assert len(selected)==len(set(selected))
    return candidates[torch.tensor(selected,device=candidates.device)],{'objective':'gallery_concept_mutual_information','temperature_scale':selection_scale,'information':trace,'direct_formula_max_error':max(errors,default=0.),'pool':len(candidates),'initial_seed':'highest_public_gallery_mass'}
