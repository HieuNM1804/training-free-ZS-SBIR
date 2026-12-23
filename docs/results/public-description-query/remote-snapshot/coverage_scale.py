"""Gallery coverage over public text concepts; no class metadata or query pool."""
import torch
@torch.inference_mode()
def coverage_order(index, budget=256, pool=2048, temperature_scale=100.):
    candidates=index.word_order[:min(pool,len(index.source))]
    chunks=[]
    for row in index.gallery_logits.split(256):
        p=(temperature_scale*row).softmax(1)[:,candidates]
        chunks.append(p/p.amax(1,keepdim=True).clamp_min(1e-20))
    affinity=torch.cat(chunks)
    covered=torch.zeros(len(affinity),device=affinity.device)
    selected=[];gains=[];objective=[]
    for _ in range(min(budget,len(candidates))):
        gain=(affinity-covered[:,None]).clamp_min(0).sum(0)
        if selected:gain[selected]=-torch.inf
        choice=int(gain.argmax());gains.append(float(gain[choice]))
        selected.append(choice);covered=torch.maximum(covered,affinity[:,choice]);objective.append(float(covered.sum()))
    assert len(set(selected))==len(selected)
    return candidates[torch.tensor(selected,device=candidates.device)],{'selected_pool_columns':selected,'marginal_gains':gains,'coverage_objective':objective,'pool_size':len(candidates),'gallery_count':len(affinity)}
