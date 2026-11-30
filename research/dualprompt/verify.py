"""Independent rank formula and reconstruction from archived prompt strings."""
from pathlib import Path
import sys,json,hashlib,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'dualprompt-sbir-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'runtime-recovery')]
from data import load
from native_clip import build_model
from prompts import OfflineTokenizer

def rank_metrics(q,g,ql,gl,split):
    ap=[];pr=[];cut=200 if split=='sketchy_2' else len(g);pk=200 if split=='sketchy_2' else 100
    gl=gl.cuda();ql=ql.cuda()
    for start in range(0,len(q),128):
        ranks=(q[start:start+128]@g.T).argsort(dim=1,descending=True)[:,:cut]
        hit=(gl[ranks]==ql[start:start+128,None]).float()
        cumulative=hit.cumsum(1)/torch.arange(1,cut+1,device='cuda')
        ap.append(((hit*cumulative).sum(1)/hit.sum(1).clamp_min(1)).cpu())
        pr.append(hit[:,:pk].mean(1).cpu())
    return torch.cat(ap),torch.cat(pr)

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    report=json.loads((O/(split+'.json')).read_text())
    assert report['source_sha256']==hashlib.sha256((O/'pilot.py').read_bytes()).hexdigest()
    saved=torch.load(O/(split+'.pt'),weights_only=True)
    records=json.loads((O/(split+'-prompts.json')).read_text())
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,all_labels,all_q=load('sketch',classes);_,gl,g=load('photo',classes)
    index=saved['selected'];q=all_q[index].cuda();g=g.cuda();ql=all_labels[index]
    assert [paths[i] for i in index.tolist()]==report['selected_paths']
    assert torch.equal(ql,saved['query_labels']) and torch.equal(gl,saved['gallery_labels'])
    tokenizer=OfflineTokenizer(P);jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    base={r:torch.load(P/(r+'.pt'),weights_only=True).cuda() for r in ('drawing','photo')}
    corr={};shuffled={};add={}
    for role in base:
        for key,dest in [('correlative',corr),('shuffled',shuffled)]:
            tokens=tokenizer(records[role][key]).cuda()
            dest[role]=torch.cat([normalize(model.encode_text(t).float(),dim=-1) for t in tokens.split(128)])
        add[role]=torch.stack([normalize(base[role][[i]+ctx].sum(0),dim=0) for i,ctx in enumerate(records[role]['contexts'])])
    del model;torch.cuda.empty_cache()
    # Invariance to gallery row order, using a separately constructed Boolean incidence.
    top=(g@base['photo'].T).topk(4,dim=1).indices
    binary=(torch.arange(601,device='cuda')[None,None,:]==top[:,:,None]).any(1).float()
    reverse=binary.flip(0);corr_matrix=(reverse.T@reverse)/reverse.sum(0).clamp_min(1)[:,None]
    corr_matrix.fill_diagonal_(0)
    assert torch.equal(corr_matrix.cpu(),saved['correlation'])
    posterior={};results={};max_mix_error=0.
    for name,a,b in [('baseline',base,None),('dualprompt_core',base,corr),('correlative_only',corr,None),('permuted_context',base,shuffled),('additive_context',base,add)]:
        qlog=100*q@a['drawing'].T;glog=100*g@a['photo'].T
        if b is not None:
            qlog=(qlog+100*q@b['drawing'].T)/2
            glog=(glog+100*g@b['photo'].T)/2
            # Original pilot averages vectors, source algorithm averages logits.
            qsame=100*q@((a['drawing']+b['drawing'])/2).T
            max_mix_error=max(max_mix_error,float((qlog-qsame).abs().max()))
            # Use identical arithmetic to isolate evaluator verification from tiny GEMM-order ties.
            qlog=qsame;glog=100*g@((a['photo']+b['photo'])/2).T
        qp=qlog.softmax(-1).mean(1);gp=glog.softmax(-1)
        ap,precision=rank_metrics(qp,gp,ql,gl,split)
        ap_error=float((ap-saved[name+'_ap']).abs().max());p_error=float((precision-saved[name+'_precision']).abs().max())
        assert ap_error<2e-5 and p_error<2e-6,(name,ap_error,p_error)
        results[name]=dict(max_ap_error=ap_error,max_precision_error=p_error,mAP=100*float(ap.mean()))
    full_q=(100*all_q.cuda()@base['drawing'].T).softmax(-1).mean(1)
    full_g=(100*g@base['photo'].T).softmax(-1)
    full_ap,full_precision=rank_metrics(full_q,full_g,all_labels,gl,split)
    torch.save(dict(ap=full_ap,precision=full_precision),O/(split+'-full-baseline.pt'))
    verification=dict(split=split,rows=results,gallery_order_invariant=True,max_equal_mixture_logit_error=max_mix_error,
        full_baseline=dict(queries=len(all_q),mAP=100*float(full_ap.mean()),precision=100*float(full_precision.mean())),
        gradients=False,training=False,seconds=time.time()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/(split+'-verification.json')).write_text(json.dumps(verification,indent=2));print(json.dumps(verification))

if __name__=='__main__':main(sys.argv[1])
