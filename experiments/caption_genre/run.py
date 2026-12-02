"""Public caption support filters concepts without target identities."""
from pathlib import Path
import json,os,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'caption-genre-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from genre_evaluation import evaluate


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    _,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    old=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
    assert old['paths']==sample['paths'];q=old['native'].cuda()
    bank=torch.load(O/'caption-bank.pt',weights_only=True,map_location='cuda')
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    model=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),raw['source'],100.)
    caption_ids=torch.cat([(x@bank['features'].T).topk(8,dim=-1).indices for x in q.split(128)])
    mask=bank['support'][caption_ids].any(1);counts=mask.sum(-1);fallback=counts==0;mask[fallback]=True
    scores=normalize(q.double(),dim=-1)@model.source.T
    values,ids=scores.masked_fill(~mask,-torch.inf).topk(8,dim=-1)
    weights=(100*values).softmax(-1);posterior=torch.zeros_like(scores).scatter_(1,ids,weights)
    assert torch.isfinite(posterior).all() and float((posterior.sum(-1)-1).abs().max())<1e-12
    native_values,native_ids=scores.topk(8,dim=-1)
    native_posterior=torch.zeros_like(scores).scatter_(1,native_ids,(100*native_values).softmax(-1))
    native=model(q);check=float((native-vector_query(model,q,native_posterior)).abs().max());assert check<1e-6
    outputs=dict(native=native,genre_deleted_caption_filter=vector_query(model,q,posterior),genre_deleted_top1_text=bank['features'][caption_ids[:,0]])
    evidence=dict(caption_ids=caption_ids.cpu(),support_counts=counts.cpu(),fallback=fallback.cpu(),selected_ids=ids.cpu(),selected_weights=weights.cpu(),support=mask.cpu(),native_ids=native_ids.cpu(),native_reconstruction_error=check)
    evaluate(split,outputs,g,ql[sample['indices']],gl,sample,evidence,coverage,start)


if __name__=='__main__':main(sys.argv[1])
