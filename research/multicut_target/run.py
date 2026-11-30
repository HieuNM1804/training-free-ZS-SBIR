from pathlib import Path
import sys,json,time
import torch
P=Path('/kaggle/working/clip-rank');O=P/'multicut-target-control'
sys.path[:0]=[str(O),str(P/'contour-occupancy'),str(P/'finch-group-diagnosis'),str(P/'lexical-centroid-control'),str(P/'two-mechanism-feasibility')]
import data
from partition import build
from evaluation import assess

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True);sel=old['selected']
    full=torch.load(P/'target-vocabulary-full'/(split+'.pt'),weights_only=True)
    assert torch.equal(ql,full['query_labels']) and torch.equal(gl,full['gallery_labels'])
    bank=torch.load(P/'target-vocabulary-full'/(split+'-banks.pt'),weights_only=True)['augmented']
    q=q.cuda();g=g.cuda();qp=(100*q@bank['drawing'].cuda().T).softmax(-1).mean(1);gp=(100*g@bank['photo'].cuda().T).softmax(-1)
    trees=torch.load(P/'coupled-tree-inference-control'/(split+'-trees.pt'),weights_only=False)
    parts,raw,construction=build(q,g,trees,old)
    neighbors=torch.load(P/'two-mechanism-feasibility'/(split+'-banks.pt'),weights_only=True)['neighbors'].cuda()
    saved,report=assess(split,qp,gp,ql,gl,sel,parts,neighbors,full)
    torch.save(saved,O/(split+'.pt'));torch.save(raw,O/(split+'-graphs.pt'))
    report.update(construction=construction,selected_paths=[paths[i] for i in sel.tolist()],seconds=time.time()-start,training=False,gradients=False,instance_labels_in_construction=False,novelty='low; multicut prior-art transfer')
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
