from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'tda-stream-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'two-mechanism-feasibility')]
import data
from verify import metric
from checks import fixture
from stream import process

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    reference=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    lookup={n:i for i,n in enumerate(paths)};sel=torch.tensor([lookup[n] for n in reference])
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    fixture_check=fixture();print('FIXTURE',fixture_check,flush=True)
    qout,qs=process(q.cuda(),d,sel);gout,gs=process(g.cuda(),p,torch.arange(len(g)))
    qr,qrs=process(q.cuda(),d,sel,True);gr,grs=process(g.cuda(),p,torch.arange(len(g)),True)
    qout['reverse']=qr['full'];gout['reverse']=gr['full']
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl);reports={};checks={};base=None
    for name in ('baseline','positive','negative','full','reverse'):
        ap,precision=data.evaluate(qout[name],gout[name],ql[sel],gl,split)
        a,b=metric(qout[name],gout[name],ql[sel],gl,split)
        ae=float((ap-a).abs().max());pe=float((precision-b).abs().max());assert ae<2e-6 and pe<2e-6
        reports[name]=data.summary(ap,precision,base);checks[name]=dict(ap_max_error=ae,precision_max_error=pe)
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if base is None:base=ap
        print(name,json.dumps(reports[name]),flush=True)
    prior=torch.load(P/'public-vocabulary-control'/(split+'.pt'),weights_only=True)
    error=float((saved['baseline_ap']-prior['baseline_ap']).abs().max());assert error<2e-6
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,verification=checks,fixture=fixture_check,baseline_error=error,
        streams=dict(sketch=qs,photo=gs,sketch_reverse=qrs,photo_reverse=grs),selected_paths=reference,
        seconds=time.time()-start,transductive=True,gradients=False,training=False,novelty='low',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
