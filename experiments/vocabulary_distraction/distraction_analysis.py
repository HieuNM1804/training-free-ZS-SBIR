"""Candidate-set diagnostics use labels and never define an inference method."""
from collections import Counter
import torch
from torch.nn.functional import normalize


def analyze(x,labels,bank,truth,words,classes,ap=None):
    x=normalize(x.double(),dim=-1);labels=labels.to(x.device)
    public=x@bank['public'].T;closed=x@bank['classes'].T
    covered_classes=truth>=0;covered=covered_classes[labels]
    public_pred=public.argmax(-1);closed_pred=closed.argmax(-1)
    public_correct=public_pred==truth[labels]
    covered_ids=truth[covered_classes]
    restricted_ids=covered_ids[public[:,covered_ids].argmax(-1)]
    restricted_correct=restricted_ids==truth[labels]
    assert not bool((public_correct&covered&~restricted_correct).any())
    missing=~covered_classes
    union=torch.cat([public,closed[:,missing]],-1)
    union_truth=truth.clone();union_truth[missing]=601+torch.arange(int(missing.sum()),device=x.device)
    union_correct=union.argmax(-1)==union_truth[labels]
    rows=torch.arange(len(x),device=x.device)
    true_score=closed[rows,labels]
    wrong=closed.clone();wrong[rows,labels]=-torch.inf
    closed_margin=true_score-wrong.max(-1).values
    result=dict(samples=len(x),covered_examples=int(covered.sum()),
        public_covered_top1=float(public_correct[covered].double().mean()),
        restricted_covered_top1=float(restricted_correct[covered].double().mean()),
        closed_all_top1=float((closed_pred==labels).double().mean()),
        union_all_top1=float(union_correct.double().mean()),
        mean_closed_margin=float(closed_margin.mean()))
    groups=dict(public_correct=covered&public_correct,
        recovered_by_restriction=covered&~public_correct&restricted_correct,
        still_wrong_after_restriction=covered&~restricted_correct,
        absent_name_closed_correct=~covered&(closed_pred==labels),
        absent_name_closed_wrong=~covered&(closed_pred!=labels))
    result['groups']={k:dict(count=int(m.sum()),native_mAP=float(ap[m.cpu()].mean()) if ap is not None and m.any() else None) for k,m in groups.items()}
    pairs=[(classes[int(c)],words[int(w)]) for c,w in zip(labels.cpu(),public_pred.cpu())]
    counts=Counter(pair for i,pair in enumerate(pairs) if not bool(public_correct[i]))
    result['frequent_public_predictions']=[dict(truth=c,predicted=w,count=n) for (c,w),n in counts.most_common(30)]
    evidence=dict(labels=labels.cpu(),public_pred=public_pred.cpu(),closed_pred=closed_pred.cpu(),closed_margin=closed_margin.cpu(),covered=covered.cpu(),restricted_correct=restricted_correct.cpu(),union_correct=union_correct.cpu())
    return result,evidence
