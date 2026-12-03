"""Descriptive class-level uncertainty; no method or inference settings change."""
from pathlib import Path
import json,hashlib
import torch
from scipy.stats import t
P=Path('/kaggle/working/clip-rank');O=P/'routing-information-cost-v1'

def interval(values,labels):
    classes=labels.unique();means=torch.stack([values[labels==c].double().mean() for c in classes])
    mean=float(means.mean());se=float(means.std(unbiased=True)/len(means)**.5)
    radius=float(t.ppf(.975,len(means)-1))*se
    return dict(class_count=len(classes),class_mean=mean,class_se=se,descriptive_t_interval=[mean-radius,mean+radius],class_values=means.tolist(),class_ids=classes.tolist())

def main():
    torch.set_num_threads(2);output={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        path=O/(split+'-evidence.pt');e=torch.load(path,weights_only=True,map_location='cpu');wins={}
        for name,result in e['results'].items():
            costs=result['cost'].reshape(-1,2)
            wins[name]=(costs[:,0]<costs[:,1]).double()+.5*(costs[:,0]==costs[:,1]).double()
        row={name:interval(value,e['labels']) for name,value in wins.items()}
        row['native_minus_uniform']=interval(wins['native']-wins['uniform'],e['labels'])
        row['evidence_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();output[split]=row
        print('UNCERTAINTY',split,json.dumps({k:{n:v for n,v in d.items() if n not in ['class_values','class_ids']} for k,d in row.items() if isinstance(d,dict)}),flush=True)
    report=dict(results=output,scope='Descriptive across-class t intervals on repeatedly inspected fixed cohorts. Classes are not asserted independent draws; intervals are not confirmatory significance tests. No new parameter, threshold, method, or experimental group is introduced.')
    (O/'uncertainty.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
