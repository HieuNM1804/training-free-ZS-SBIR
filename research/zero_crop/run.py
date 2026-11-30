from pathlib import Path
import sys,json
import torch
P=Path('/kaggle/working/clip-rank');O=P/'zero-crop-size-control'
sys.path[:0]=[str(O),str(P/'contour-occupancy'),str(P/'finch-group-diagnosis'),str(P/'lexical-centroid-control')]
import data
from metrics import evaluate
from readout import bootstrap
from selection import subsets

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,_=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    raw=torch.load(P/'zero-sbir-control'/(split+'-features.pt'),weights_only=True)
    old=torch.load(P/'zero-sbir-control'/(split+'.pt'),weights_only=True);sel=raw['selected']
    assert torch.equal(sel,old['selected']) and torch.equal(ql[sel],old['query_labels']) and torch.equal(gl,old['gallery_labels'])
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    outputs,indices,profile=subsets(raw,db);gp=(100*g.cuda()@pb.T).softmax(-1)
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,indices=indices,baseline_ap=old['baseline_ap']);reports={};checks={}
    for name,x in outputs.items():
        ap,pr,checks[name]=evaluate(x,gp,ql[sel],gl,split)
        saved[name+'_ap']=ap;saved[name+'_precision']=pr
        reports[name]=dict(**data.summary(ap,pr,old['baseline_ap']),**bootstrap(ap,old['baseline_ap'],ql[sel]))
        print(split,name,reports[name],flush=True)
    assert torch.equal(saved['entropy_ap'],old['selected_mean_ap'])
    comparisons={name:dict(**bootstrap(saved[name+'_ap'],saved['entropy_ap'],ql[sel]),delta_mAP=float((saved[name+'_ap']-saved['entropy_ap']).mean()*100)) for name in ['largest','random']}
    torch.save(saved,O/(split+'.pt'))
    (O/(split+'.json')).write_text(json.dumps(dict(reports=reports,checks=checks,profile=profile,comparisons=comparisons,entropy_replay_exact=True,training=False,gradients=False),indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
