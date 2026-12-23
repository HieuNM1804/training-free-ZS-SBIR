"""Concave facility coverage over a fixed unlabeled gallery."""
import torch

@torch.inference_mode()
def logarithmic_coverage(index,budget,pool=2048,temperature_scale=70.,epsilon=.1):
    assert epsilon>0
    candidates=index.word_order[:min(pool,len(index.source))]
    rows=[]
    for row in index.gallery_logits.split(256):
        affinity=(temperature_scale*row).softmax(1)[:,candidates]
        rows.append(affinity/affinity.amax(1,keepdim=True).clamp_min(1e-20))
    affinity=torch.cat(rows)
    transformed=torch.log1p(affinity/epsilon)
    covered=torch.zeros(len(affinity),device=affinity.device)
    selected=[];gains=[];objectives=[]
    for _ in range(min(budget,len(candidates))):
        gain=(transformed-covered[:,None]).clamp_min(0).sum(0)
        if selected:gain[selected]=-torch.inf
        choice=int(gain.argmax());predicted=float(gain[choice]);before=float(covered.sum())
        selected.append(choice)
        covered=torch.maximum(covered,transformed[:,choice])
        after=float(covered.sum())
        assert after>=before-1e-3
        assert abs((after-before)-predicted)<.05
        gains.append(predicted);objectives.append(after)
    assert len(selected)==len(set(selected))
    direct=torch.log1p(affinity[:,selected].amax(1)/epsilon)
    assert torch.equal(direct,covered)
    return candidates[torch.tensor(selected,device=candidates.device)],{
        'objective':'sum_log_max_coverage','epsilon':epsilon,'gains':gains,
        'objective_values':objectives,'pool':len(candidates),'gallery_count':len(covered)}
