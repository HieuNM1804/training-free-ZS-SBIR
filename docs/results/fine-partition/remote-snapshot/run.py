from pathlib import Path
import sys,json,time
import torch
from checks import fixture,infer,purity
P=Path('/kaggle/working/clip-rank');O=P/'fine-partition-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from hierarchy import means
from metrics import evaluate

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    checks=dict(fixture=fixture());classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True);sel=old['selected'];qc,gc=old['partitions']['independent']
    levels=torch.load(P/'finch-group-diagnosis'/(split+'.pt'),weights_only=True)
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda();q=q.cuda();g=g.cuda()
    qp=(100*q@db.T).softmax(-1).mean(1);gp=(100*g@pb.T).softmax(-1)
    qf,qa,checks['query_tree']=infer(levels['query_partitions'],100*torch.nn.functional.normalize(q.mean(1),dim=1)@db.T,qc)
    gf,ga,checks['photo_tree']=infer(levels['gallery_partitions'],100*g@pb.T,gc)
    partitions=dict(coarse=(qc,gc),atoms=(qa,ga),fine=(qf,gf),query_fine=(qf,gc),photo_fine=(qc,gf))
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,partitions=partitions);reports={};base=None
    for name in ['baseline',*partitions]:
        primary=None
        if name!='baseline':
            a,b=partitions[name];primary=(means(qp,a)@means(gp,b).T)[a[sel]][:,b]
        ap,pr,checks[name]=evaluate(qp[sel],gp,ql[sel],gl,split,primary)
        if base is None:base=ap
        saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]=data.summary(ap,pr,base)
        print(name,reports[name],flush=True)
    for name,key in [('baseline','baseline'),('coarse','independent')]:
        checks[name+'_replay']=float((saved[name+'_ap']-old[key+'_ap']).abs().max());assert checks[name+'_replay']<2e-6
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,checks=checks,purity={n:[purity(ql,a),purity(gl,b)] for n,(a,b) in partitions.items()},seconds=time.time()-start,gradients=False,training=False,novelty='low, atomic restriction ablation')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)