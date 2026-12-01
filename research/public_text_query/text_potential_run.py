"""Full, post-hoc bottleneck analysis; never an eligible retrieval method."""
from pathlib import Path
import sys,json,hashlib,torch
from lean_index import LeanPublicIndex
from text_potential import diagnose
P=Path('/kaggle/working/clip-rank');O=P/'public-text-potential-v19'
sys.path.insert(0,str(P/'contour-occupancy'));import data

@torch.inference_mode()
def run(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    audit=json.loads((P/'public-lean-index-v19'/(split+'.json')).read_text())
    assert audit['reference_ap_max_error']==0
    assert audit['score_audit']['singleton_score_max_error']==0
    path=P/'public-lean-index-v19'/(split+'-index.pt')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==audit['index_sha256']
    index=LeanPublicIndex.load(path)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    del classes
    q=q[:,0].cuda();cut=200 if split=='sketchy_2' else len(g)
    report,arrays=diagnose(index,q,ql,gl,cut)
    reference=torch.load(P/'public-release-replay-v19'/(split+'.pt'),weights_only=True)['ap']
    assert len(reference)==len(q)
    for row in report['classes']:
        row['current_mAP']=float(reference[ql==row['class_id']].mean()*100)
    report.update(split=split,queries=len(q),gallery=len(g),current_mAP=float(reference.mean()*100),
                  index_sha256=audit['index_sha256'],gradient_enabled=torch.is_grad_enabled())
    assert not torch.is_grad_enabled()
    torch.save(arrays,O/(split+'.pt'))
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    print('DIAGNOSTIC',{k:v for k,v in report.items() if k!='classes'},flush=True)
if __name__=='__main__':
    for split in sys.argv[1:]:run(split)
