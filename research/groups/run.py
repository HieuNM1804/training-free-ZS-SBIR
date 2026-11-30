from pathlib import Path
import sys,json,time
import torch
P=Path('/kaggle/working/clip-rank');O=P/'domain-group-identifiability'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
from inference import identify
from evaluation import evaluate

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    reference=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    lookup={n:i for i,n in enumerate(paths)};sel=torch.tensor([lookup[n] for n in reference])
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@d.T).softmax(-1).mean(1);gp=(100*g.cuda()@p.T).softmax(-1)
    assignments,matching=identify(qp,gp,ql,gl,len(classes))
    qp=qp[sel];labels=ql[sel];reports={};checks={};saved=dict(selected=sel,query_labels=labels,gallery_labels=gl);base=None
    for name in ('baseline','independent','hungarian','random'):
        predicted=None if name=='baseline' else assignments[name][labels]
        ap,precision,check=evaluate(qp,gp,labels,gl,predicted,split)
        reports[name]=data.summary(ap,precision,base);checks[name]=check
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if base is None:base=ap
        print(name,reports[name],flush=True)
    old=torch.load(P/'public-vocabulary-control'/(split+'.pt'),weights_only=True)
    error=float((saved['baseline_ap']-old['baseline_ap']).abs().max());assert error<2e-6
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,verification=checks,baseline_error=error,matching=matching,
        class_names_for_interpretation=classes,selected_paths=reference,seconds=time.time()-start,
        label_assisted=True,transductive=True,gradients=False,training=False)
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
