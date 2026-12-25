"""Ext-1 diagnostics. Operates on certified query-level receipts after scoring."""
import numpy as np
from report import load,Bootstrap,write

def analyze():
    meta,z=load()
    bs=Bootstrap(z['class_ids'])
    a=z['ap_all'].astype(float)*100
    f=z['path_data']
    def ci(v):return bs.ci(bs.total(v))
    # These are secondary contrasts and cannot promote a failed pilot.
    J={'global_text':{5:1,13:-1},'local_text':{6:1,10:-1},
       'local_visual':{10:1,13:-1},'local_semantic':{6:1,5:-1},
       'interaction':{6:1,10:-1,5:-1,13:1},'sketch':{11:1,5:-1},
       'photo':{12:1,5:-1},'both_minus_sum':{6:1,5:1,11:-1,12:-1},
       'global_vs_visual_control':{5:1,4:-1},'after_vs_before':{6:1,9:-1},
       'global_vs_local_logit':{5:1,9:-1},'photo_after_sketch':{6:1,11:-1},
       'sketch_after_photo':{6:1,12:-1},'photo_minus_sketch':{12:1,11:-1},
       'photo_vs_visual':{12:1,4:-1}}
    stats={}
    for k,w in J.items():
        effect=lambda v:sum(v[:,i]*n for i,n in w.items())
        q=effect(a)
        stats[k]=dict(weights={meta['modes'][i]:n for i,n in w.items()},AP=ci(q),
            AP200=ci(effect(z['ap200'].astype(float)*100)),
            bands=[ci(effect(z[b].astype(float)*100))for b in meta['fields'][-4:]],
            hits=ci(effect(z['hits200'].astype(float))),
            source_wins=ci(effect(100*f[:,7,:,2])),
            deep_repair=ci(effect(100*f[:,3,:,1])),
            better=int((q>0).sum()),worse=int((q<0).sum()))
    idx=[(12,5),(6,11),(5,11),(12,6)]
    concordance=np.logical_and.reduce([bs.total(a[:,i]-a[:,j])>0 for i,j in idx])
    stats['concordant_classes']=[name for name,ok in zip(meta['classes'],concordance) if ok]
    write('factorial.json',stats)
if __name__=='__main__':analyze()
