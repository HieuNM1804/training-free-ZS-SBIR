from pathlib import Path
import sys,json,time
import numpy as np
import torch
P=Path('/kaggle/working/clip-rank');O=P/'categorical-concept-control'
sys.path[:0]=[str(O),str(P/'contour-occupancy'),str(P/'finch-group-diagnosis'),str(P/'lexical-centroid-control')]
import data
from merge import agglomerate,fixture
from evaluation import assess

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@db.T).softmax(-1).mean(1);gp=(100*g.cuda()@pb.T).softmax(-1)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(ql[old['selected']],old['query_labels']) and torch.equal(gl,old['gallery_labels'])
    trees=torch.load(P/'coupled-tree-inference-control'/(split+'-trees.pt'),weights_only=False)
    qt,gt=trees['query'],trees['photo'];nq=int(qt['atoms'].max())+1;ng=int(gt['atoms'].max())+1
    def atom_counts(prob,tree,n):
        votes=prob.argmax(1).cpu();flat=tree['atoms']*601+votes
        result=torch.bincount(flat,minlength=n*601).reshape(n,601).double().numpy()
        assert result.sum()==len(prob)
        return result
    a=atom_counts(qp,qt,nq);b=atom_counts(gp,gt,ng)
    qa,qcheck=agglomerate(a);ga,gcheck=agglomerate(b)
    parts={'independent_tree':old['partitions']['independent'],'independent_free':(torch.from_numpy(qa)[qt['atoms']],torch.from_numpy(ga)[gt['atoms']])}
    traces=dict(independent_query=qcheck,independent_gallery=gcheck)
    permutation=np.random.default_rng(137).permutation(a.shape[1])
    for name,photo in [('joint',b),('word_shuffle',b[:,permutation])]:
        labels,traces[name]=agglomerate(np.concatenate([a,photo]))
        parts[name]=(torch.from_numpy(labels[:nq])[qt['atoms']],torch.from_numpy(labels[nq:])[gt['atoms']])
    saved,report=assess(split,qp,gp,ql,gl,old,parts)
    torch.save(saved,O/(split+'.pt'))
    report.update(traces=traces,fixture=fixture(),seconds=time.time()-start,gradients=False,training=False,novelty='low',transductive=True,selected_paths=[paths[i] for i in old['selected'].tolist()])
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
