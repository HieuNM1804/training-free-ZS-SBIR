from pathlib import Path
import sys,json,time
import torch
P=Path('/kaggle/working/clip-rank');O=P/'lexical-competition-diagnosis'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'two-mechanism-feasibility')]
import data
from verify import metric
from reader import read

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    ref=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    lookup={n:i for i,n in enumerate(paths)};sel=torch.tensor([lookup[n] for n in ref]);q=q[sel].cuda();ql=ql[sel];g=g.cuda()
    words=json.loads((P/'words.json').read_text());outputs={};numerics={}
    for role,x,sketch in [('drawing',q,True),('photo',g,False)]:
        old=torch.load(P/(role+'.pt'),weights_only=True).cuda()
        b=torch.load(P/'public-vocabulary-control'/(role+'-bank.pt'),weights_only=True)
        ids=[i for i,w in enumerate(b['words']) if w not in set(words)]
        public=torch.cat((old,b['bank'][ids].cuda()))
        outputs[role],numerics[role]=read(x,old,public,sketch)
    saved=dict(selected=sel,query_labels=ql,gallery_labels=gl);reports={};checks={};base=None
    for name in ('native','normalizer','numerator','expanded'):
        qp=outputs['drawing'][name];gp=outputs['photo'][name]
        ap,precision=data.evaluate(qp,gp,ql,gl,split);a,p=metric(qp,gp,ql,gl,split)
        ae=float((ap-a).abs().max());pe=float((precision-p).abs().max());assert ae<2e-6 and pe<2e-6
        reports[name]=data.summary(ap,precision,base);checks[name]=dict(ap_max_error=ae,precision_max_error=pe)
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if base is None:base=ap
        print(name,json.dumps(reports[name]),flush=True)
    previous=torch.load(P/'public-vocabulary-control'/(split+'.pt'),weights_only=True)
    endpoints={n:float((saved[n+'_ap']-previous[k+'_ap']).abs().max()) for n,k in [('native','baseline'),('expanded','union')]}
    assert max(endpoints.values())<2e-6,endpoints
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,checks=checks,endpoint_errors=endpoints,numerics=numerics,selected_paths=ref,seconds=time.time()-start,gradients=False,training=False)
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
