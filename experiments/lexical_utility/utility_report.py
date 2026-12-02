"""Describe word utility without turning class-specific oracles into inference."""
from pathlib import Path
from collections import Counter
import json,torch
O=Path('/kaggle/working/clip-rank/lexical-utility-v1')

def record(split,table,precision,labels,classes,words,roles,metadata):
    ids=roles['ids'];truth=roles['truth'];covered=truth>=0
    utility=table[labels[:,None],ids]
    exact=torch.full((len(labels),),float('nan'));exact[covered]=table[labels[covered],truth[covered]]
    top1_exact=covered&(ids[:,0]==truth)
    mismatch=covered&~top1_exact
    oracle,oracle_ids=table.max(-1)
    groups=dict(exact_top1=top1_exact,covered_mismatch=mismatch,uncovered=~covered)
    rows={}
    for name,m in groups.items():
        rows[name]=dict(count=int(m.sum()),native_mAP=float(roles['results']['native']['ap'][m].mean()),
            top1_word_mAP=float(utility[m,0].mean()),top8_weighted_word_AP=float((utility[m]*roles['weights'][m]).sum(-1).mean()),
            class_best_word_oracle_AP=float(oracle[labels[m]].mean()))
        if name!='uncovered':rows[name]['exact_name_word_mAP']=float(exact[m].mean())
    comparisons=dict(covered_mismatch_count=int(mismatch.sum()),
        mismatch_predicted_word_at_least_exact=int((mismatch&(utility[:,0]>=exact)).sum()),
        mismatch_mean_predicted_minus_exact=float((utility[mismatch,0]-exact[mismatch]).mean()))
    counts=Counter((int(c),int(w)) for c,w in zip(labels,ids[:,0]))
    pairs=[dict(class_name=classes[c],word=words[w],count=n,word_mAP=float(table[c,w]),
        best_word=words[int(oracle_ids[c])],best_word_oracle_mAP=float(oracle[c]))
        for (c,w),n in counts.most_common(40)]
    report=dict(split=split,diagnostic_only=True,inference_eligible=False,full_benchmark=False,
        queries=len(labels),classes=len(classes),vocabulary=601,groups=rows,comparisons=comparisons,
        common_pairs=pairs,metadata=metadata,
        limitation='These word vectors omit query-dependent transport. Word AP and oracle comparisons diagnose string mismatch and output geometry; they are not new query retrieval metrics or language-ground-truth annotations.')
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(word_class_ap=table,word_class_precision=precision,classes=classes,words=words,
        indices=roles['indices'],paths=roles['paths'],query_labels=labels,selected_word_utility=utility),O/(split+'-evidence.pt'))
    print('UTILITY_RESULT',split,json.dumps(dict(groups=rows,comparisons=comparisons)),flush=True)
