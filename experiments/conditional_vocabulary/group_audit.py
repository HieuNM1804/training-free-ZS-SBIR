"""Descriptive public-text group concentration; no selection by test labels."""
from pathlib import Path
import json,os,sys,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    c=torch.load(P/'vocabulary-geometry-v1/g601-v20000.pt',map_location='cuda',weights_only=True)
    atoms=c['atoms'];owner=torch.cat([(a@atoms[:601].T).argmax(-1) for a in atoms.split(512)])
    owner[:601]=torch.arange(601,device='cuda');counts=owner.bincount(minlength=601)
    rows=[]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        q,*_=load_split(split);statistics=[]
        for batch in q.split(64):
            x=normalize(batch.double(),dim=-1)
            x=normalize(x-(x@c['domain'])@c['domain'].T,dim=-1)
            x=normalize(x-(x@c['common'])@c['common'].T,dim=-1)
            x=normalize((x@c['input_basis'])*c['input_scale'],dim=-1)
            scores=x@atoms.T;anchors=scores[:,:601].topk(8,dim=-1).indices
            gate=(owner[None,:,None]==anchors[:,None,:]).any(-1)
            for variant,selection in [('unrestricted',scores),('conditional',scores.masked_fill(~gate,-torch.inf))]:
                ids=selection.topk(8,dim=-1).indices
                groups=owner[ids];ordered=groups.sort(-1).values
                unique=1+(ordered[:,1:]!=ordered[:,:-1]).sum(-1)
                concentration=(groups[:,:,None]==groups[:,None,:]).sum(-1).max(-1).values
                statistics.append(dict(variant=variant,n=len(x),unique=float(unique.sum()),largest=float(concentration.sum()),group_size=float(counts[groups].float().mean(-1).sum())))
        summary={}
        for variant in ['unrestricted','conditional']:
            chosen=[r for r in statistics if r['variant']==variant];n=sum(r['n'] for r in chosen)
            summary[variant]={k:sum(r[k] for r in chosen)/n for k in ['unique','largest','group_size']}
        rows.append(dict(split=split,queries=len(q),summary=summary))
    report=dict(group_count=601,word_count=20000,mean_group_size=float(counts.float().mean()),maximum_group_size=int(counts.max()),minimum_group_size=int(counts.min()),rows=rows,labels_used=False,diagnostic_only=True)
    (P/'conditional-vocabulary-v1/group-audit.json').write_text(json.dumps(report,indent=2))
    print('GROUP_AUDIT',json.dumps(report),flush=True)
if __name__=='__main__':main()
