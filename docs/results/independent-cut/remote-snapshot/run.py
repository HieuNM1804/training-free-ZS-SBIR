from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'independent-cut-confirmation'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from hierarchy import means
from metrics import evaluate
from analysis import contrasts

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@d.T).softmax(-1).mean(1);gp=(100*g.cuda()@p.T).softmax(-1)
    source=P/'coupled-tree-inference-control'/(split+'.pt')
    frozen=torch.load(source,weights_only=True)
    previous=torch.load(P/'two-mechanism-feasibility'/('full-'+split+'.pt'),weights_only=True)
    meta=json.loads((P/'two-mechanism-feasibility'/('full-'+split+'.json')).read_text())
    pathhash=hashlib.sha256(json.dumps(paths).encode()).hexdigest()
    assert pathhash==meta['query_paths_sha256']
    assert torch.equal(ql,previous['query_labels']) and torch.equal(gl,previous['gallery_labels'])
    saved=dict(query_labels=ql,gallery_labels=gl);reports={};checks={};base=None
    for name in ('baseline','budget','independent'):
        primary=None
        if name!='baseline':
            qc,gc=frozen['partitions'][name]
            primary=(means(qp,qc)@means(gp,gc).T)[qc.cuda()][:,gc.cuda()]
        ap,precision,check=evaluate(qp,gp,ql,gl,split,primary)
        if base is None:
            error=float((ap-previous['native_ap']).abs().max());assert error<2e-6,error
            base=ap;checks['reference_error']=error
        reports[name]=data.summary(ap,precision,base);checks[name]=check
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        print(name,json.dumps(reports[name]),flush=True)
    saved['donor64_ap']=previous['native_donor64_ap']
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,queries=len(q),gallery=len(g),reports=reports,checks=checks,
        comparisons=contrasts(saved),query_paths_sha256=pathhash,
        partition_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seconds=time.time()-start,gradients=False,training=False,transductive=True,novelty='low')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
