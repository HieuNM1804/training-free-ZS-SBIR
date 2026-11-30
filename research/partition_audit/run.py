from pathlib import Path
import sys,json,time
import torch
from histograms import histograms
P=Path('/kaggle/working/clip-rank');O=P/'partition-information-audit'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from hierarchy import means
from metrics import evaluate

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True);sel=old['selected'];qc,gc=old['partitions']['independent']
    assert torch.equal(ql[sel],old['query_labels']) and torch.equal(gl,old['gallery_labels'])
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@db.T).softmax(-1).mean(1);gp=(100*g.cuda()@pb.T).softmax(-1)
    c=int(max(ql.max(),gl.max()))+1;qh,qstats=histograms(ql,qc,c);gh,gstats=histograms(gl,gc,c)
    qo=torch.nn.functional.one_hot(ql[sel],c).float().cuda();go=torch.nn.functional.one_hot(gl,c).float().cuda()
    scores=dict(baseline=None,grouped=(means(qp,qc)@means(gp,gc).T)[qc[sel]][:,gc],
        oracle_groups=(qh@gh.T)[qc[sel]][:,gc],oracle_query=(qo@gh.T)[:,gc],
        oracle_gallery=(qh@go.T)[qc[sel]],oracle_both=qo@go.T)
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl);reports={};checks={};base=None
    for name,primary in scores.items():
        ap,pr,checks[name]=evaluate(qp[sel],gp,ql[sel],gl,split,primary)
        if base is None:base=ap
        saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]=data.summary(ap,pr,base)
        print(name,reports[name],flush=True)
    for name,key in [('baseline','baseline'),('grouped','independent')]:
        checks[name+'_replay']=float((saved[name+'_ap']-old[key+'_ap']).abs().max());assert checks[name+'_replay']<2e-6
    assert float((saved['oracle_both_ap']-1).abs().max())<2e-6
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,checks=checks,query_groups=qstats,gallery_groups=gstats,
        seconds=time.time()-start,gradients=False,training=False,labels_used='oracle diagnosis only')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)