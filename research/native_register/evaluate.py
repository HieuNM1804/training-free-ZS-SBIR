from pathlib import Path
import sys,json
import torch
P=Path('/kaggle/working/clip-rank');O=P/'native-register-recycling'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from metrics import evaluate

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    x=torch.load(O/(split+'-features.pt'),weights_only=True);sel=x['selected']
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(sel,old['selected'][:256]) and torch.equal(ql[sel],x['labels'])
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    gallery=(100*g.cuda()@pb.T).softmax(-1)
    queries={'cached':(100*q.cuda()@db.T).softmax(-1).mean(1)[sel]}
    queries.update({n:(100*v.cuda()@db.T).softmax(-1).mean(1) for n,v in x['features'].items()})
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl);reports={};checks={};base=None
    for name,query in queries.items():
        ap,pr,checks[name]=evaluate(query,gallery,ql[sel],gl,split)
        if base is None:base=ap
        saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]=data.summary(ap,pr,base)
        print(name,reports[name],flush=True)
    checks['cached_replay']=float((saved['cached_ap']-old['baseline_ap'][:256]).abs().max())
    assert checks['cached_replay']<2e-6
    checks['native_ap_difference']=float((saved['native_ap']-saved['cached_ap']).abs().max())
    checks['native_mean_difference']=float((saved['native_ap']-saved['cached_ap']).mean()*100)
    torch.save(saved,O/(split+'.pt'))
    (O/(split+'.json')).write_text(json.dumps(dict(split=split,reports=reports,checks=checks,gradients=False,training=False,novelty='low, kurtotic register transfer control'),indent=2))
    print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
