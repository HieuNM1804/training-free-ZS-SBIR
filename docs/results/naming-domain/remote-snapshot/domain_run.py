from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'naming-domain-transfer'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from metrics import evaluate
from naming import naming,verify

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    source=P/'coupled-tree-inference-control'/(split+'.pt');old=torch.load(source,weights_only=True)
    sel=old['selected'];gc=old['partitions']['independent'][1]
    ref=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())
    assert [paths[i] for i in sel.tolist()]==ref['selected_paths']
    drawing=torch.load(P/'public-vocabulary-control/drawing-bank.pt',weights_only=True)
    photo=torch.load(P/'public-vocabulary-control/photo-bank.pt',weights_only=True)
    assert drawing['words']==photo['words'];words=drawing['words']
    db=drawing['bank'].cuda();pb=photo['bank'].cuda();g=g.cuda();q=q.cuda()
    top=torch.cat([(chunk@pb.T).topk(5,dim=1).indices.cpu() for chunk in g.split(512)])
    photo_banks,assignment=naming(top,gc)
    qc=old['partitions']['independent'][0]
    qtop=torch.cat([(chunk@db.T).mean(1).topk(5,dim=1).indices.cpu() for chunk in q.split(512)])
    sketch_banks,sketch_assignment=naming(qtop,qc)
    photo_ids=set(photo_banks['independent']);sketch_ids=set(sketch_banks['independent'])
    banks=dict(photo_names=sorted(photo_ids),sketch_names=sorted(sketch_ids),shared_names=sorted(photo_ids&sketch_ids),union_names=sorted(photo_ids|sketch_ids))
    assert all(len(ids)>1 for ids in banks.values())
    assignment=dict(photo=assignment,sketch=sketch_assignment,photo_words=len(photo_ids),sketch_words=len(sketch_ids),shared_words=len(photo_ids&sketch_ids))
    checks=dict(assignment_fixture=verify())
    nq=(100*q@torch.load(P/'drawing.pt',weights_only=True).cuda().T).softmax(-1).mean(1)[sel]
    ng=(100*g@torch.load(P/'photo.pt',weights_only=True).cuda().T).softmax(-1)
    base,pr,checks['baseline']=evaluate(nq,ng,ql[sel],gl,split)
    checks['baseline_replay']=float((base-old['baseline_ap']).abs().max());assert checks['baseline_replay']<2e-6
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,baseline_ap=base,baseline_precision=pr)
    reports=dict(baseline=data.summary(base,pr,base))
    for name,ids in banks.items():
        qp=(100*q[sel]@db[ids].T).softmax(-1).mean(1);gp=(100*g@pb[ids].T).softmax(-1)
        ap,pr,checks[name]=evaluate(qp,gp,ql[sel],gl,split)
        saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]=data.summary(ap,pr,base)
        print(name,len(ids),reports[name],flush=True)
    prior=torch.load(P/'scd-naming-control'/(split+'.pt'),weights_only=True)
    checks['photo_replay']=float((saved['photo_names_ap']-prior['independent_ap']).abs().max())
    assert checks['photo_replay']<2e-6
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,banks={n:[words[i] for i in ids] for n,ids in banks.items()},
        assignment=assignment,checks=checks,seconds=time.time()-start,partition_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),gradients=False,training=False,novelty='low, naming evidence source ablation')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)