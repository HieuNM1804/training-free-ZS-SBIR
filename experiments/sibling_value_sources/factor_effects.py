import math
import torch
from scipy.stats import t
from analysis import grouped

def summarize_effects(results,labels,source_ids):
    effects={};summary={};mask=torch.ones(len(labels),dtype=torch.bool)
    for measure in ['ap','margin']:
        f={int(k):v[measure].double() for k,v in results.items()};values={}
        for name,bit in [('incoming_residual',1),('attention_increment',2),('mlp_increment',4)]:
            value=torch.zeros_like(f[0])
            for subset in range(8):
                if subset&bit:continue
                size=subset.bit_count()
                weight=math.factorial(size)*math.factorial(2-size)/6
                value+=weight*(f[subset|bit]-f[subset])
            values[name]=value
        total=f[7]-f[0]
        assert float((sum(values.values())-total).abs().max())<1e-12
        values['total']=total
        values['residual_minus_attention']=values['incoming_residual']-values['attention_increment']
        effects[measure]=values;summary[measure]={}
        for name,value in values.items():
            row=grouped(value,labels,source_ids,mask)
            classes=torch.stack([value[labels==c].mean() for c in labels.unique()])
            radius=float(t.ppf(.975,len(classes)-1)*classes.std(unbiased=True)/math.sqrt(len(classes)))
            row['descriptive_class_t95']=[float(classes.mean())-radius,float(classes.mean())+radius]
            summary[measure][name]=row
    return effects,summary
