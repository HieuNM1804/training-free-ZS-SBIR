from pathlib import Path
import sys,json,time
import torch
P=Path('/kaggle/working/clip-rank');O=P/'text-anchored-partition-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from hierarchy import means
from metrics import evaluate,quality
from cut import select
from checks import fixture
from torch.nn.functional import normalize

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    reference=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    lookup={n:i for i,n in enumerate(paths)};sel=torch.tensor([lookup[n] for n in reference])
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@d.T).softmax(-1).mean(1);gp=(100*g.cuda()@p.T).softmax(-1)
    old=torch.load(P/'finch-group-diagnosis'/(split+'.pt'),weights_only=True)
    partitions={'level0':[],'anchored':[],'permuted':[]};details={}
    for role,x,y,levels in [('sketch',100*normalize(q.mean(1),dim=1).cuda()@d.T,ql,old['query_partitions']),('photo',100*g.cuda()@p.T,gl,old['gallery_partitions'])]:
        votes=x.cpu();permutation=torch.randperm(len(votes),generator=torch.Generator().manual_seed(137))
        partitions['level0'].append(levels[0]);details[role]={}
        for name,v in [('anchored',votes),('permuted',votes[permutation])]:
            labels,info=select(levels,v);partitions[name].append(labels)
            details[role][name]=dict(inference=info,quality=quality(labels,y))
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,partitions=partitions);reports={};checks={};base=None
    for name in ('baseline','level0','anchored','permuted'):
        primary=None
        if name!='baseline':
            qc,gc=partitions[name];affinity=means(qp,qc)@means(gp,gc).T
            primary=affinity[qc[sel].cuda()][:,gc.cuda()]
        ap,precision,check=evaluate(qp[sel],gp,ql[sel],gl,split,primary)
        reports[name]=data.summary(ap,precision,base);checks[name]=check
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if base is None:base=ap
        print(name,reports[name],flush=True)
    assert float((saved['baseline_ap']-old['baseline_ap']).abs().max())<2e-6
    assert float((saved['level0_ap']-old['level0_ap']).abs().max())<2e-6
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,verification=checks,fixture=fixture(),partitions=details,selected_paths=reference,
        seconds=time.time()-start,transductive=True,gradients=False,training=False,novelty='low')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
