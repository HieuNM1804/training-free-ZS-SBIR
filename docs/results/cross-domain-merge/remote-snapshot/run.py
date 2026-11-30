from pathlib import Path
import sys,json,time
import torch
P=Path('/kaggle/working/clip-rank');O=P/'cross-domain-merge-diagnosis'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from hierarchy import means
from evidence import merge_rows,report,verify

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@d.T).softmax(-1).mean(1);gp=(100*g.cuda()@p.T).softmax(-1)
    saved=torch.load(P/'finch-group-diagnosis'/(split+'.pt'),weights_only=True)
    partitions={'sketch':saved['query_partitions'],'photo':saved['gallery_partitions']}
    features={'sketch':qp,'photo':gp};labels={'sketch':ql,'photo':gl};out={}
    for role,other in [('sketch','photo'),('photo','sketch')]:
        opposite=partitions[other]
        level=next(i for i,y in enumerate(opposite) if int(y.max())+1<=512)
        prototype=means(features[other],opposite[level])
        x=features[role];cross=(x@prototype.T).argmax(1).cpu()
        noun=x.argmax(1).cpu();perm=torch.randperm(len(x),generator=torch.Generator().manual_seed(137))
        rows=merge_rows(partitions[role],labels[role],dict(cross=cross,noun=noun,permuted=cross[perm]))
        out[role]=dict(witness_level=level,witness_groups=len(prototype),rows=rows,report=report(rows))
        print(split,role,json.dumps(out[role]['report']),flush=True)
    result=dict(split=split,roles=out,fixture=verify(),seconds=time.time()-start,gradients=False,training=False)
    (O/(split+'.json')).write_text(json.dumps(result,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
