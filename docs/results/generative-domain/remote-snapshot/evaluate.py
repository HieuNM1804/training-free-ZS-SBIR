from pathlib import Path
import sys,json,time
import torch
from analysis import discrimination,contrasts
P=Path('/kaggle/working/clip-rank');O=P/'generative-domain-factorial'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from metrics import evaluate

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=data.load('sketch',classes);gallery,gl,g=data.load('photo',classes)
    old=torch.load(P/'generative-noun-likelihood'/(split+'.pt'),weights_only=True);sel=old['selected']
    gs=torch.randperm(len(gallery),generator=torch.Generator().manual_seed(137))[:256]
    parts=[]
    for shard in range(2):
        name=split+'-'+str(shard)+'-scores'
        record=json.loads((O/(name+'.json')).read_text())
        assert record['paths']==[gallery[i] for i in gs[shard*128:(shard+1)*128].tolist()]
        parts.append(torch.load(O/(name+'.pt'),weights_only=True)['log_scores'])
    fp=torch.cat(parts).cuda().softmax(-1);fq=old['posterior'].cuda()
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    cq=(100*q.cuda()@db.T).softmax(-1).mean(1)[sel];cp=(100*g.cuda()@pb.T).softmax(-1)[gs]
    saved=dict(selected=sel,gallery_selected=gs,query_labels=ql[sel],gallery_labels=gl[gs]);reports={};checks={};auc={};base=None
    for name,a,b in [('clip_clip',cq,cp),('florence_clip',fq,cp),('clip_florence',cq,fp),('florence_florence',fq,fp)]:
        ap,pr,checks[name]=evaluate(a,b,ql[sel],gl[gs],split)
        if base is None:base=ap
        saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]=data.summary(ap,pr,base)
        saved[name+'_auc'],auc[name]=discrimination(a@b.T,ql[sel],gl[gs])
        print(name,reports[name],flush=True)
    torch.save(saved,O/(split+'.pt'))
    missing=int((ql[sel,None]!=gl[gs][None,:]).all(1).sum())
    out=dict(split=split,reports=reports,checks=checks,auc=auc,contrasts=contrasts(saved),queries_without_positive=missing,query_count=128,gallery_count=256,gradients=False,training=False,benchmark_result=False)
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
