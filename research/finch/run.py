from pathlib import Path
import sys,json,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'finch-group-diagnosis'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
from hierarchy import hierarchy,means,verify_components
from metrics import quality,evaluate

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes);q=q.cuda();g=g.cuda()
    reference=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    lookup={n:i for i,n in enumerate(paths)};sel=torch.tensor([lookup[n] for n in reference])
    qc,qi=hierarchy(normalize(q.mean(1),dim=1));gc,gi=hierarchy(g)
    qc_quality=[quality(x,ql) for x in qc];gc_quality=[quality(x,gl) for x in gc]
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q@d.T).softmax(-1).mean(1);gp=(100*g@p.T).softmax(-1)
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,query_partitions=qc,gallery_partitions=gc)
    reports={};checks={};base=None
    for level in [-1]+list(range(min(3,len(qc),len(gc)))):
        name='baseline' if level<0 else 'level'+str(level);primary=None
        if level>=0:
            affinity=means(qp,qc[level])@means(gp,gc[level]).T
            primary=affinity[qc[level][sel].cuda()][:,gc[level].cuda()]
        ap,precision,check=evaluate(qp[sel],gp,ql[sel],gl,split,primary)
        reports[name]=data.summary(ap,precision,base);checks[name]=check
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if base is None:base=ap
        print(name,reports[name],flush=True)
    old=torch.load(P/'public-vocabulary-control'/(split+'.pt'),weights_only=True)
    error=float((saved['baseline_ap']-old['baseline_ap']).abs().max());assert error<2e-6
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,verification=checks,fixture=verify_components(),baseline_error=error,
        query_hierarchy=qi,gallery_hierarchy=gi,query_quality=qc_quality,gallery_quality=gc_quality,
        selected_paths=reference,seconds=time.time()-start,transductive=True,gradients=False,training=False,novelty='low')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
