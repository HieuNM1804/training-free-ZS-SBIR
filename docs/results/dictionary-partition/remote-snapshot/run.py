from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'dictionary-partition-factorial'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from hierarchy import means
from metrics import evaluate
from analysis import posterior,comparisons,check_means

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    source=P/'coupled-tree-inference-control'/(split+'.pt')
    old=torch.load(source,weights_only=True);sel=old['selected'];qc,gc=old['partitions']['independent']
    ref=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())
    assert [paths[i] for i in sel.tolist()]==ref['selected_paths']
    assert torch.equal(ql[sel],old['query_labels']) and torch.equal(gl,old['gallery_labels'])
    nq=(100*q.cuda()@torch.load(P/'drawing.pt',weights_only=True).cuda().T).softmax(-1).mean(1)[sel]
    ng=(100*g.cuda()@torch.load(P/'photo.pt',weights_only=True).cuda().T).softmax(-1)
    base,precision,basecheck=evaluate(nq,ng,ql[sel],gl,split)
    assert float((base-old['baseline_ap']).abs().max())<2e-6
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,baseline_ap=base,baseline_precision=precision,
        native_grouped_ap=old['independent_ap'],native_grouped_precision=old['independent_precision'])
    qp=posterior(q,torch.load(P/'public-vocabulary-control/drawing-bank.pt',weights_only=True)['bank'].cuda())
    gp=posterior(g,torch.load(P/'public-vocabulary-control/photo-bank.pt',weights_only=True)['bank'].cuda())
    qm=means(qp,qc);gm=means(gp,gc);checks=dict(baseline=basecheck,mean_q=check_means(qp,qc,qm),mean_g=check_means(gp,gc,gm))
    for name in ['public','public_grouped']:
        primary=None if name=='public' else (qm@gm.T)[qc[sel].cuda()][:,gc.cuda()]
        ap,pr,checks[name]=evaluate(qp[sel] if primary is None else nq,gp if primary is None else ng,ql[sel],gl,split,primary)
        saved[name+'_ap']=ap;saved[name+'_precision']=pr
        print(name,data.summary(ap,pr,base),flush=True)
    prior=torch.load(P/'public-vocabulary-control'/(split+'.pt'),weights_only=True)
    checks['public_replay']=float((saved['public_ap']-prior['public_ap']).abs().max())
    assert checks['public_replay']<2e-6,checks
    reports={n:data.summary(saved[n+'_ap'],saved[n+'_precision'],base) for n in ['baseline','native_grouped','public','public_grouped']}
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,comparisons=comparisons(saved),checks=checks,seconds=time.time()-start,
        partition_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),gradients=False,training=False,novelty='diagnostic only')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)