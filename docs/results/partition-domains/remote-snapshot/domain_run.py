from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'independent-cut-confirmation/domain-ablation'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from hierarchy import means
from metrics import evaluate
from domain_analysis import contrast,check_means

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    frozen=P/'coupled-tree-inference-control'/(split+'.pt')
    old=torch.load(frozen,weights_only=True);sel=old['selected'];qc,gc=old['partitions']['independent']
    reference=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    assert [paths[i] for i in sel.tolist()]==reference
    assert torch.equal(ql[sel],old['query_labels']) and torch.equal(gl,old['gallery_labels'])
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@d.T).softmax(-1).mean(1);gp=(100*g.cuda()@p.T).softmax(-1)
    qm=means(qp,qc);gm=means(gp,gc)
    mean_checks=dict(sketch=check_means(qp,qc,qm),photo=check_means(gp,gc,gm))
    grouped_q=qm[qc[sel].cuda()];grouped_g=gm[gc.cuda()]
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl);reports={};checks={};base=None
    for name in ('baseline','sketch','photo','both'):
        primary=None
        if name=='sketch':primary=(qm@gp.T)[qc[sel].cuda()]
        elif name=='photo':primary=(qp[sel]@gm.T)[:,gc.cuda()]
        elif name=='both':primary=(qm@gm.T)[qc[sel].cuda()][:,gc.cuda()]
        ap,precision,check=evaluate(qp[sel],gp,ql[sel],gl,split,primary)
        reports[name]=data.summary(ap,precision,base);checks[name]=check
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if base is None:base=ap
        print(name,json.dumps(reports[name]),flush=True)
    replay={n:float((saved[n+'_ap']-old[k+'_ap']).abs().max()) for n,k in [('baseline','baseline'),('both','independent')]}
    assert max(replay.values())<2e-6,replay
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,checks=checks,replay_errors=replay,mean_checks=mean_checks,
        comparisons=contrast(saved),partition_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
        seconds=time.time()-start,gradients=False,training=False,transductive=True,novelty='ablation only')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
