from pathlib import Path
import sys,json,time
import torch
P=Path('/kaggle/working/clip-rank');O=P/'bipartite-closure-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from hierarchy import means
from metrics import evaluate,quality
from graph import build

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    ref=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    lookup={n:i for i,n in enumerate(paths)};sel=torch.tensor([lookup[n] for n in ref])
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@d.T).softmax(-1).mean(1);gp=(100*g.cuda()@p.T).softmax(-1)
    old=torch.load(P/'finch-group-diagnosis'/(split+'.pt'),weights_only=True)
    qc=old['query_partitions'][0];gc=old['gallery_partitions'][0]
    qm=means(qp,qc);gm=means(gp,gc);partitions,graph=build(qm,gm)
    reports={};checks={};qualities={};base=None
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,group_partitions=partitions)
    for name in ('baseline','level0','closure','reciprocal','permuted'):
        primary=None
        if name=='level0':primary=(qm@gm.T)[qc[sel].cuda()][:,gc.cuda()]
        elif name!='baseline':
            qa,ga=partitions[name];qy=qa[qc];gy=ga[gc]
            primary=(qy[sel,None].cuda()==gy[None,:].cuda()).float()
            _,joint=torch.unique(torch.cat((qy,gy)),return_inverse=True)
            qualities[name]=quality(joint,torch.cat((ql,gl)))
        ap,precision,check=evaluate(qp[sel],gp,ql[sel],gl,split,primary)
        reports[name]=data.summary(ap,precision,base);checks[name]=check
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if base is None:base=ap
        print(name,reports[name],flush=True)
    for name in ('baseline','level0'):assert float((saved[name+'_ap']-old[name+'_ap']).abs().max())<2e-6
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,verification=checks,graph=graph,joint_quality=qualities,
        selected_paths=ref,seconds=time.time()-start,gradients=False,training=False,transductive=True,novelty='low')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
