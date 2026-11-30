from pathlib import Path
import torch
from data import evaluate,summary
from verify import metric
P=Path('/kaggle/working/clip-rank');O=P/'dominant-value-mediation'

def evaluate_all(split,features,cached,gallery,ql,gl,selected):
    drawing=torch.load(P/'drawing.pt',weights_only=True).cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).cuda()
    gp=(100*gallery.cuda()@photo.T).softmax(-1)
    reports={};checks={};saved=dict(selected=selected,query_labels=ql,gallery_labels=gl);base=None
    for name,x in dict(cached=cached,**features).items():
        qp=(100*x.cuda()@drawing.T).softmax(-1).mean(1)
        ap,precision=evaluate(qp,gp,ql,gl,split)
        a,p=metric(qp,gp,ql,gl,split)
        ae=float((ap-a).abs().max());pe=float((precision-p).abs().max())
        assert ae<2e-6 and pe<2e-6,(name,ae,pe)
        checks[name]=dict(ap_max_error=ae,precision_max_error=pe)
        reports[name]=summary(ap,precision,base)
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if base is None:base=ap
        print(name,reports[name],flush=True)
    previous=torch.load(P/'public-vocabulary-control'/(split+'.pt'),weights_only=True)
    error=float((saved['cached_ap']-previous['baseline_ap']).abs().max());assert error<2e-6
    checks['cached_baseline_error']=error
    torch.save(saved,O/(split+'.pt'))
    return reports,checks
