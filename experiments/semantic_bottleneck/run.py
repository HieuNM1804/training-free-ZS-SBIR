"""Separate inference outputs from label-assisted, nondeployable diagnostics."""
from pathlib import Path
import hashlib,json,os,re,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'semantic-bottleneck-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from predict import load_model
from ablation_protocol import protocol
from diagnostics import per_query_metrics
from native_posterior import NativePosterior


@torch.inference_mode()
def vector_query(model, q, probabilities):
    rows=[]
    for raw,p in zip(q.double().split(128),probabilities.double().split(128)):
        raw=normalize(raw,dim=-1)
        x=normalize(raw-(raw@model.domain)@model.domain.T,dim=-1)
        x=normalize(x-(x@model.common)@model.common.T,dim=-1)
        x=normalize((x@model.input_basis)*model.input_scale,dim=-1)
        text=8*p@model.target
        transport=(x@model.rotation_left)@model.rotation_right
        text=.9*text+.1*transport
        text=normalize(((text@model.output_basis)*model.output_scale)@model.output_basis.T,dim=-1)
        rows.append(normalize(text,dim=-1).float())
    return torch.cat(rows)


@torch.inference_mode()
def main(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();official=protocol();q,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'last-block-causal-v1'/(split+'-features.pt'),weights_only=True)
    indices=sample['indices'];paths=sample['paths'];q=q[indices];ql=ql[indices]
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    source=normalize(bank['source'].double(),dim=-1);target=normalize(bank['target'].double(),dim=-1)
    base=load_model('cuda');constants=torch.load(B/'constants.pt',weights_only=True,map_location='cuda')
    reference=NativePosterior(constants,bank['source'].float(),100.)
    scores=normalize(q.double(),dim=-1)@source.T;values,ids=scores.topk(8,dim=-1)
    posterior=torch.zeros_like(scores).scatter_(1,ids,(100*values).softmax(-1))
    photo_posterior=(100*normalize(g.double(),dim=-1)@target.T).softmax(-1)
    native=vector_query(base,q,posterior)
    native_error=float((native-reference(q)).abs().max());assert native_error<1e-6
    # Unit-vector construction preserves ordering by q_posterior dot g_posterior.
    overlap_q=torch.cat([normalize(posterior,dim=-1),posterior.new_zeros(len(q),1)],1)
    extra=(1-photo_posterior.square().sum(-1,keepdim=True)).clamp_min(0).sqrt()
    overlap_g=torch.cat([photo_posterior,extra],1)
    direct=posterior[:17]@photo_posterior[:53].T
    implied=overlap_q[:17]@overlap_g[:53].T*posterior[:17].norm(dim=-1,keepdim=True)
    overlap_identity_error=float((direct-implied).abs().max());assert overlap_identity_error<1e-12
    assert torch.allclose(overlap_g.norm(dim=-1),torch.ones(len(g),device='cuda',dtype=torch.float64),atol=1e-12)
    conditions={'native_posterior':(native,g),
                'independent_posterior_overlap':(overlap_q,overlap_g),
                'independent_bhattacharyya':(posterior.sqrt(),photo_posterior.sqrt())}
    # Labels enter only below this line, after every deployable score is fixed.
    words=json.loads((B/'words.json').read_text());classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    canon=lambda s:re.sub('[^a-z0-9]','',s.lower());lookup={canon(w):i for i,w in enumerate(words)}
    label_word=torch.tensor([lookup.get(canon(c),-1) for c in classes],device='cuda')
    truth=label_word[ql.cuda()];covered=truth>=0
    top1=ids[:,0]==truth;top8=(ids==truth[:,None]).any(-1)
    oracle=torch.zeros_like(posterior).scatter_(1,truth.clamp_min(0)[:,None],1.)
    conditions['top8_support_oracle']=(vector_query(base,q,torch.where((covered&top8)[:,None],oracle,posterior)),g)
    conditions['covered_name_oracle']=(vector_query(base,q,torch.where(covered[:,None],oracle,posterior)),g)
    groups={'covered_top1':covered&top1,'covered_ranks2_8':covered&top8&~top1,
            'covered_missing_top8':covered&~top8,'uncovered':~covered}
    metric=per_query_metrics();rows=[];saved={}
    for name,(query,gallery) in conditions.items():
        ap,precision,mk,pk=metric(query.float(),gallery.float(),ql,gl,split)
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(precision.mean()),map_k=mk,p_k=pk,
                 label_oracle=name.endswith('oracle'),groups={})
        for key,mask in groups.items():
            mask=mask.cpu();row['groups'][key]=dict(count=int(mask.sum()),mAP=float(ap[mask].mean()) if mask.any() else None)
        rows.append(row);saved[name]=dict(ap=ap,precision=precision);print('RESULT',split,json.dumps(row),flush=True)
    photo_truth=label_word[gl.cuda()];photo_covered=photo_truth>=0
    report=dict(split=split,sampled_queries=len(q),gallery=len(g),full_benchmark=False,diagnostic_only=True,
        results=rows,coverage=coverage,protocol=official,official_evaluator=True,training=False,gradients=False,augmentation=False,
        gallery_statistics_used=False,photo_text_scores_for_diagnosis=True,parameters_selected_on_unseen=False,
        label_oracles_are_not_methods=True,native_query_error=native_error,overlap_identity_error=overlap_identity_error,
        photo_recognition=dict(covered=int(photo_covered.sum()),top1=float((photo_posterior.argmax(-1)==photo_truth)[photo_covered].float().mean()),
            top8=float((photo_posterior.topk(8).indices==photo_truth[:,None]).any(-1)[photo_covered].float().mean())),seconds=time.time()-start)
    torch.save(dict(results=saved,paths=paths,indices=indices,groups={k:v.cpu() for k,v in groups.items()}),O/(split+'-ap.pt'))
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)
if __name__=='__main__':main(sys.argv[1])
