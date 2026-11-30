"""Full-query paired ablation using already frozen text banks and neighbors."""
from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'two-mechanism-feasibility'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary
from banks import donor_mean
from report import interactions

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes);q=q.cuda();g=g.cuda()
    frozen=torch.load(O/(split+'-banks.pt'),weights_only=True)
    ids=frozen['neighbors'].cuda();assert len(ids)==len(g)
    saved=dict(query_labels=ql,gallery_labels=gl);reports={};base=None
    for name,bank in frozen['banks'].items():
        qp=(100*q@bank['drawing'].cuda().T).softmax(-1).mean(1)
        gp=(100*g@bank['photo'].cuda().T).softmax(-1)
        for suffix,photo in [('',gp),('_donor64',donor_mean(gp,ids))]:
            key=name+suffix;ap,precision=evaluate(qp,photo,ql,gl,split)
            reports[key]=summary(ap,precision,base);saved[key+'_ap']=ap;saved[key+'_precision']=precision
            if base is None:base=ap
            print(key,json.dumps(reports[key]),flush=True)
    torch.save(saved,O/('full-'+split+'.pt'))
    result=dict(split=split,queries=len(q),gallery=len(g),reports=reports,interactions=interactions(saved),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        frozen_banks_sha256=hashlib.sha256((O/(split+'-banks.pt')).read_bytes()).hexdigest(),
        query_paths_sha256=hashlib.sha256(json.dumps(paths).encode()).hexdigest(),
        gradients=False,training=False,seconds=time.time()-start,novelty='low; existing controls only')
    (O/('full-'+split+'.json')).write_text(json.dumps(result,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
