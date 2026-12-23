"""Retrospective layer audit. Class labels are used only for diagnostic measurements."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
P=Path('/kaggle/working/clip-rank');S=P/'sketchy';OUT=P/'residual-evidence-audit'
CK='/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'

def read(role,cats):
    pieces=[torch.load(OUT/f'{role}-{h}.pt',weights_only=True,map_location='cpu') for h in range(4)]
    base=[torch.load(S/f'tu-{role}-{h}.pt',weights_only=True,map_location='cpu') for h in range(4)]
    for x,b in zip(pieces,base,strict=True):assert x['names']==b[0]
    names=sum([x['names'] for x in pieces],[])
    ids=sorted((i for i,n in enumerate(names) if Path(n).parent.name in cats),key=names.__getitem__)
    return torch.cat([x['states'] for x in pieces])[ids],torch.cat([x[1] for x in base])[ids].cuda(),torch.tensor([cats.index(Path(names[i]).parent.name) for i in ids],device='cuda')

def lens(h,sd):
    n=F.layer_norm(h.float(),(768,),sd['visual.ln_post.weight'].float(),sd['visual.ln_post.bias'].float())
    return F.normalize((n.half()@sd['visual.proj']).float(),dim=-1)

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.manual_seed(42)
    cats=json.loads((P/'classes.json').read_text())[split]
    model=torch.jit.load(CK,map_location='cuda').eval();sd=model.state_dict()
    tokenizer={};exec((P/'export.py').read_text().split('\npt = ')[0],tokenizer)
    vocab=tokenizer['tokenizer']; banks={}
    for role,fmt in [('sketch','a drawing of a {}.'),('photo','a photo of the {}.')]:
        seq=vocab([fmt.format(c) for c in cats])['input_ids'];ids=torch.zeros(len(seq),77,device='cuda',dtype=torch.long)
        for i,row in enumerate(seq):ids[i,:len(row)]=torch.tensor(row,device='cuda')
        banks[role]=F.normalize(model.encode_text(ids).float(),dim=-1)
    draw,photo=[torch.load(P/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    gh,gb,gy=read('photo',cats);qh,qb,qy=read('sketch',cats)
    gp=(100*(gb@photo.T)).softmax(1);qp=(100*(qb@draw.T)).softmax(1)
    pairs=[];top1=[]
    for i in range(0,len(qb),128):
        scores=qp[i:i+128]@gp.T;match=qy[i:i+128,None].eq(gy[None]);a=scores.masked_fill(~match,-torch.inf).argmax(1);b=scores.masked_fill(match,-torch.inf).argmax(1)
        pairs.append(torch.stack((a,b),1));top1.append(gy[scores.argmax(1)])
    pair=torch.cat(pairs);wrong=torch.cat(top1)!=qy;contrast=gp[pair[:,0]]-gp[pair[:,1]]
    records=[];arrays={};query_accuracy=[]
    for layer in range(13):
        qx=lens(qh[:,layer].cuda(),sd);gx=lens(gh[:,layer].cuda(),sd)
        qpred=(qx@banks['sketch'].T).argmax(1);gpred=(gx@banks['photo'].T).argmax(1)
        right=qpred.eq(qy);query_accuracy.append(right.cpu().numpy())
        margins=((100*(qx@draw.T)).softmax(1)*contrast).sum(1)
        records.append(dict(layer=layer,sketch_classification=float(right.float().mean()*100),photo_classification=float(gpred.eq(gy).float().mean()*100),hard_pair_win_rate=float((margins[wrong]>0).float().mean()*100),pair_win_rate_all=float((margins>0).float().mean()*100)))
        arrays[f'query_prediction_{layer}']=qpred.cpu().numpy();arrays[f'pair_margin_{layer}']=margins.cpu().numpy()
    right=np.stack(query_accuracy,1);bad=~right[:,-1]
    recover=right[:,1:-1].any(1)&bad;disappear=right[:,1:-1].all(1)&bad
    out=dict(split=split,queries=len(qb),gallery=len(gb),diagnostic_only=True,baseline_no_flip_top1=float((~wrong).float().mean()*100),rows=records,final_class_errors=int(bad.sum()),early_class_correct_then_final_wrong=int(recover.sum()),all_early_classes_correct_then_final_wrong=int(disappear.sum()),final_comparison_max_delta=float((lens(qh[:,-1].cuda(),sd)-qb).abs().max()))
    np.savez_compressed(OUT/f'audit-{split}.npz',labels=qy.cpu().numpy(),**arrays);(OUT/f'{split}.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
if __name__=='__main__':main(sys.argv[1])
