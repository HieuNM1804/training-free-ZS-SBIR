from pathlib import Path
import sys,json
import torch
P=Path('/kaggle/working/clip-rank');O=P/'zero-sbir-control'
sys.path[:0]=[str(O),str(P/'contour-occupancy'),str(P/'finch-group-diagnosis'),str(P/'lexical-centroid-control')]
import data
from metrics import evaluate
from readout import bootstrap

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    raw=torch.load(O/(split+'-features.pt'),weights_only=True);sel=raw['selected']
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(sel,old['selected'][:256]) and torch.equal(ql[sel],raw['labels'])
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@db.T).softmax(-1).mean(1)[sel];gp=(100*g.cuda()@pb.T).softmax(-1)
    reports={};checks={};saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl);base=None
    conditions=dict(baseline=qp,**{k:v.cuda() for k,v in raw['outputs'].items()})
    for name,features in conditions.items():
        ap,pr,checks[name]=evaluate(features,gp,ql[sel],gl,split)
        if base is None:base=ap;assert torch.equal(ap,old['baseline_ap'][:256])
        saved[name+'_ap']=ap;saved[name+'_precision']=pr
        reports[name]=dict(**data.summary(ap,pr,base),**bootstrap(ap,base,ql[sel]))
        print(split,name,reports[name],flush=True)
    comparisons={name:dict(**bootstrap(saved['zero_ap'],saved[name+'_ap'],ql[sel]),delta_mAP=float((saved['zero_ap']-saved[name+'_ap']).mean()*100)) for name in ['standard','mean64','selected_mean','remaining_mean']}
    torch.save(saved,O/(split+'.pt'))
    (O/(split+'.json')).write_text(json.dumps(dict(reports=reports,checks=checks,comparisons=comparisons,novelty='low, ZERO transfer control',training=False,gradients=False),indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
