"""Frozen visual-head response geometry; all numerical work on Kaggle."""
from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'visual-response-calibration-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from vector_query import vector_query
from diagnostics import per_query_metrics


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def describe(x):
    x=x.double().flatten()
    if not x.numel():return dict(count=0)
    return dict(count=len(x),mean=float(x.mean()),std=float(x.std()),min=float(x.min()),max=float(x.max()),positive_fraction=float((x>0).double().mean()))


@torch.inference_mode()
def construct(q,h,source,projector,bias,gain):
    z=h.double()@projector;norm=z.norm(dim=-1,keepdim=True)
    native=normalize(q.double(),dim=-1)@source.T
    offset=bias[None]/norm
    scores=dict(native=native,offset_only=native-offset,gain_only=native*gain,
                offset_and_gain=(native-offset)*gain)
    return scores,norm


@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
    for n in ['constants.pt','raw-text-bank.pt','words.json']:assert sha(B/n)==cfg['assets'][n]
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    assert digest(model)==cfg['clip_parameter_sha256']
    projector=model.visual.proj.detach().double();gamma=model.visual.ln_post.weight.detach().double();beta=model.visual.ln_post.bias.detach().double()
    assert float(gamma.abs().min())>1e-8
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda');source=bank['source'].double()
    base=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    folded=gamma[:,None]*projector;folded=folded-folded.mean(0,keepdim=True)
    weights=source@folded.T;magnitude=weights.norm(dim=-1);bias=source@(beta@projector)
    gain=magnitude.mean()/magnitude
    gram=folded.T@folded
    variance_from_metric=(source@gram*source).sum(-1)
    covariance_error=float((variance_from_metric-magnitude.square()).abs().max());assert covariance_error<1e-10
    construction=dict(pullback_norm=describe(magnitude),gain=describe(gain),offset=describe(bias),
        covariance_identity_error=covariance_error,centered_weight_error=float(weights.mean(-1).abs().max()),
        minimum_visual_LN_gain=float(gamma.abs().min()),source='Frozen visual ln_post gain, bias and proj; fixed601 source bank',
        isotropic_null_is_hypothesis=True,normalization_power=1,temperature=100,parameter_sha256=cfg['clip_parameter_sha256'])
    assert digest(model)==cfg['clip_parameter_sha256'] and all(not p.requires_grad and p.grad is None for p in model.parameters());del model
    metric=per_query_metrics();reports={};table=[]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        hp=P/'projection-completion-v1'/(split+'-raw.pt');assert sha(hp)==deps['hidden'][split]
        raw=torch.load(hp,weights_only=True,map_location='cpu');h=raw['query_hidden'].double().cuda()
        assert torch.equal(raw['projector'].cuda(),projector)
        q,g,ql,gl,coverage=load_split(split);sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True,map_location='cpu')
        ix=sample['indices'];q=q[ix];ql=ql[ix];assert sample['paths']==raw['query_paths']
        cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu')
        assert cache['paths']==sample['paths']
        native_cache_error=float((cache['native']-q.cpu()).abs().max());assert native_cache_error<3e-6
        q=cache['native'].cuda()
        scores,radii=construct(q,h,source,projector,bias,gain)
        u=(h-beta)/gamma;centered=u-u.mean(-1,keepdim=True)
        reconstruction=centered@weights.T+bias
        analytic=(h@projector)@source.T
        checks=dict(full_shard_vs_batch32_cache=native_cache_error,hidden_centering=float(u.mean(-1).abs().max()),affine_identity=float((reconstruction-analytic).abs().max()),
                    normalized_feature=float((normalize(h@projector,dim=-1)-normalize(q.double(),dim=-1)).abs().max()),
                    residual_score=float(((centered@weights.T)/radii*gain-scores['offset_and_gain']).abs().max()))
        assert checks['hidden_centering']<2e-6 and checks['affine_identity']<1e-4 and checks['normalized_feature']<3e-6 and checks['residual_score']<3e-6,checks
        solo,_=construct(q[:1],h[:1],source,projector,bias,gain);rev,_=construct(q[:17].flip(0),h[:17].flip(0),source,projector,bias,gain)
        checks['singleton']=max(float((solo[k]-scores[k][:1]).abs().max()) for k in scores)
        checks['order']=max(float((rev[k].flip(0)-scores[k][:17]).abs().max()) for k in scores)
        assert max(checks['singleton'],checks['order'])<1e-12
        outputs={};selection={}
        for name,s in scores.items():
            values,ids=s.topk(8,-1);prob=(100*values).softmax(-1)
            outputs[name]=vector_query(base,q,torch.zeros_like(s).scatter_(1,ids,prob))
            selection[name]=dict(ids=ids.cpu(),probabilities=prob.cpu())
        checks['native_query']=float((outputs['native']-base(q)).abs().max());assert checks['native_query']<1e-7
        # Only evaluation and mechanism analysis below receive benchmark identities.
        rp=P/'concept-roles-v1'/(split+'-evidence.pt');assert sha(rp)==deps['concept_roles'][split]
        roles=torch.load(rp,weights_only=True,map_location='cpu');assert torch.equal(ix,roles['indices']) and roles['paths']==sample['paths']
        truth=roles['truth'].cuda();covered=truth>=0;native_correct=scores['native'].argmax(-1)==truth
        false=scores['native'][covered].clone();false.scatter_(1,truth[covered,None],-torch.inf);rival=false.argmax(-1)
        native_wrong=~native_correct[covered];ratio=magnitude[truth[covered]]/magnitude[rival]
        mechanism=dict(true_to_rival_norm_ratio_all=describe(ratio),true_to_rival_norm_ratio_on_errors=describe(ratio[native_wrong]),
                       true_norm_smaller_fraction_on_errors=float((ratio[native_wrong]<1).double().mean()),
                       offset_true_minus_rival_on_errors=describe((bias[truth[covered]]-bias[rival])[native_wrong]))
        rows=[];saved={}
        for name,z in outputs.items():
            ap,pr,mk,pk=metric(z,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr)
            delta=ap-saved['native']['ap'];correct=selection[name]['ids'][:,0].cuda()==truth
            margin=scores[name][covered].gather(1,truth[covered,None]).squeeze(1)-scores[name][covered].gather(1,rival[:,None]).squeeze(1)
            row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,
                     delta_native=float(delta.mean()),class_macro_delta=float(torch.stack([delta[ql==c].double().mean() for c in ql.unique()]).mean()),
                     top1_covered=float(correct[covered].double().mean()),top8_covered=float((selection[name]['ids'].cuda()[covered]==truth[covered,None]).any(-1).double().mean()),
                     corrected=int((covered&~native_correct&correct).sum()),broken=int((covered&native_correct&~correct).sum()),
                     margin_on_native_errors=describe(margin[native_wrong]),
                     groups={k:dict(count=int(m.sum()),mAP=float(ap[m].mean()),delta=float(delta[m].mean())) for k,m in sample['groups'].items()})
            rows.append(row);table.append(dict(split=split,**{k:v for k,v in row.items() if k not in ['groups','margin_on_native_errors']}));print('RESULT',split,json.dumps(table[-1]),flush=True)
        report=dict(id='visual-response-calibration-v1',split=split,queries=len(q),gallery=len(g),full_benchmark=False,diagnostic_only=True,
                    results=rows,mechanism=mechanism,checks=checks,construction=construction,coverage=coverage,protocol=protocol(),
                    training=False,gradients=False,augmentation=False,ensemble=False,gallery_input_to_method=False,labels_input_to_method=False,
                    input_sha256=dict(hidden=deps['hidden'][split],concept_roles=deps['concept_roles'][split]),
                    source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()})
        torch.save(dict(results=saved,selection=selection,truth=truth.cpu(),indices=ix,paths=sample['paths'],scores={k:v.cpu() for k,v in scores.items()},
                        radii=radii.cpu(),pullback_norm=magnitude.cpu(),bias=bias.cpu()),O/(split+'-evidence.pt'))
        (O/(split+'.json')).write_text(json.dumps(report,indent=2));reports[split]=report
    passed=all(r['results'][2]['mAP']>r['results'][0]['mAP'] and r['results'][2]['top1_covered']>r['results'][0]['top1_covered'] and
               r['results'][3]['delta_native']>.01 and r['results'][3]['class_macro_delta']>0 for r in reports.values())
    (O/'summary.json').write_text(json.dumps(dict(id='visual-response-calibration-v1',splits=reports,table=table,gate_passed=passed,construction=construction,seconds=time.time()-start),indent=2))
    print('COMPLETE',json.dumps(dict(gate_passed=passed,seconds=time.time()-start)),flush=True)


if __name__=='__main__':main()
