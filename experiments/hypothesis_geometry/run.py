"""Isolate collapsing alternative text hypotheses under the exact baseline geometry."""
from pathlib import Path
import json,os,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'hypothesis-geometry-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from score_metrics import score_metrics


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    q,g,ql,gl,coverage=load_split(split);sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    ix=sample['indices'];q=q[ix];ql=ql[ix];groups=sample['groups']
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    model=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    reference=model(q);gallery=normalize(g.float(),dim=-1)
    scores={name:torch.empty(len(q),len(g)) for name in ['mixture','map_hypothesis','top1_hypothesis']}
    errors=[];all_weights=[];all_dispersion=[];all_norms=[];all_ids=[]
    for lo in range(0,len(q),16):
        raw=normalize(q[lo:lo+16].double(),dim=-1)
        values,ids=(raw@model.source.T).topk(8,-1);p=(100*values).softmax(-1)
        x=normalize(raw-(raw@model.domain)@model.domain.T,dim=-1)
        x=normalize(x-(x@model.common)@model.common.T,dim=-1)
        x=normalize((x@model.input_basis)*model.input_scale,dim=-1)
        transport=(x@model.rotation_left)@model.rotation_right
        atoms=.9*8*model.target[ids]+.1*transport[:,None]
        atoms=((atoms@model.output_basis)*model.output_scale)@model.output_basis.T
        norm=atoms.norm(dim=-1);unit=atoms/norm[:,:,None]
        weights=p*norm;weights=weights/weights.sum(-1,keepdim=True)
        mean=(weights[:,:,None]*unit).sum(1)
        replay=normalize(mean,dim=-1).float()
        error=float((replay-reference[lo:lo+len(raw)]).abs().max());errors.append(error);assert error<1e-6,error
        # Norm compensation makes the linear weighted sum exactly the reference.
        cosine=(unit.float()@gallery.T).transpose(1,2)
        joint=100*cosine.double()+weights.log()[:,None]
        scores['mixture'][lo:lo+len(raw)]=(joint.logsumexp(-1)/100).float().cpu()
        scores['map_hypothesis'][lo:lo+len(raw)]=(joint.max(-1).values/100).float().cpu()
        scores['top1_hypothesis'][lo:lo+len(raw)]=cosine[:,:,0].cpu()
        all_weights.append(weights.cpu());all_dispersion.append((1-mean.norm(dim=-1)).cpu());all_norms.append(norm.cpu());all_ids.append(ids.cpu())
    # No labels entered score construction. The following bins are descriptive.
    dispersion=torch.cat(all_dispersion);weights=torch.cat(all_weights);entropy=-(weights*weights.clamp_min(1e-300).log()).sum(-1)
    groups=dict(groups)
    for name,value in [('dispersion',dispersion),('entropy',entropy)]:
        for j,index in enumerate(torch.tensor_split(value.argsort(),4)):
            mask=torch.zeros(len(q),dtype=torch.bool);mask[index]=True;groups[name+'_quartile'+str(j+1)]=mask
    metric=per_query_metrics();precomputed=score_metrics();ap,pr,mk,pk=metric(reference,g,ql,gl,split);base_ap=ap
    direct=torch.stack([torch.nn.functional.cosine_similarity(z[None],g).cpu() for z in reference[:8]])
    check=precomputed(direct,g,ql[:8],gl,split)
    assert torch.equal(check[0],ap[:8]) and torch.equal(check[1],pr[:8])
    conditions=[('native_posterior',ap,pr,mk,pk)]
    for name,value in scores.items():
        assert torch.isfinite(value).all() and float(value.abs().max())<1.
        conditions.append((name,*precomputed(value,g,ql,gl,split)))
    rows=[];saved={}
    for name,ap,pr,mk,pk in conditions:
        delta=ap-base_ap;saved[name]=dict(ap=ap,precision=pr)
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),paired_query_se=float(delta.std()/len(delta)**.5),
            groups={k:dict(count=int(m.sum()),mAP=float(ap[m].mean()),delta=float(delta[m].mean()),mean_dispersion=float(dispersion[m].mean())) for k,m in groups.items()})
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,sampled_queries=len(q),gallery=len(g),full_benchmark=False,diagnostic_only=True,results=rows,
        norm_compensated_mean_max_error=max(errors),official_metric_adapter_exact=True,mean_dispersion=float(dispersion.mean()),mean_entropy=float(entropy.mean()),
        coverage=coverage,protocol=protocol(),training=False,gradients=False,augmentation=False,ensemble=False,
        parameters_selected_on_unseen=False,labels_input_to_method=False,gallery_population_statistics=False,gallery_vocabulary=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,indices=ix,paths=sample['paths'],weights=weights,dispersion=dispersion,entropy=entropy,norms=torch.cat(all_norms),ids=torch.cat(all_ids)),O/(split+'-evidence.pt'))
    print('COMPLETE',split,flush=True)


if __name__=='__main__':main(sys.argv[1])
