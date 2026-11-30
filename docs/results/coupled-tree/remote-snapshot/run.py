from pathlib import Path
import sys,json,time
import numpy as np
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'coupled-tree-inference-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from tree import build,independent,labels
from solver import solve
from checks import fixture
from evaluation import assess

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();check=fixture();print('FIXTURE',check,flush=True)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    reference=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    lookup={n:i for i,n in enumerate(paths)};sel=torch.tensor([lookup[n] for n in reference])
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    q=q.cuda();g=g.cuda();qp=(100*q@d.T).softmax(-1).mean(1);gp=(100*g@p.T).softmax(-1)
    old=torch.load(P/'finch-group-diagnosis'/(split+'.pt'),weights_only=True)
    qt=build(old['query_partitions'],100*normalize(q.mean(1),dim=1)@d.T)
    gt=build(old['gallery_partitions'],100*g@p.T)
    qi,qnodes=independent(qt);gi,gnodes=independent(gt)
    partitions=dict(budget=(qt['atoms'],gt['atoms']),independent=(qi,gi));solvers={};selected={}
    permutation=np.random.default_rng(137).permutation(601)
    for name,perm in [('coupled',None),('word_shuffle',permutation)]:
        pairs,info=solve(qt,gt,perm);print('SOLVER',name,info,flush=True)
        partitions[name]=(labels(qt,pairs[:,0].tolist()),labels(gt,pairs[:,1].tolist()))
        solvers[name]=info;selected[name]=pairs.tolist()
    report=assess(split,qp,gp,ql,gl,sel,partitions,('coupled','word_shuffle'))
    report.update(split=split,fixture=check,solvers=solvers,selected_pairs=selected,
        independent_nodes=[qnodes,gnodes],word_permutation=permutation.tolist(),selected_paths=reference,
        tree_sizes=dict(sketch_atoms=qt['count'],photo_atoms=gt['count'],sketch_nodes=len(qt['nodes']),photo_nodes=len(gt['nodes'])),
        seconds=time.time()-start,transductive=True,gradients=False,training=False,novelty='low')
    torch.save(dict(query=qt,photo=gt),O/(split+'-trees.pt'))
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
