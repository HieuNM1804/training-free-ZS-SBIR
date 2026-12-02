"""Local CLS evidence is fixed before labels are used for diagnostics."""
from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'local-cls-posterior-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from predict import load_model
from ablation_protocol import protocol
from diagnostics import per_query_metrics
from vector_query import vector_query
from readout import LocalCLS


def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    q,g,ql,gl,coverage=load_split(split);sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    paths=sample['paths'];ix=sample['indices'];q=q[ix];ql=ql[ix];groups=sample['groups']
    reference=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
    assert paths==reference['paths']
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    reader=LocalCLS(model);raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda');source=normalize(raw['source'].float(),dim=-1)
    scale=float(model.logit_scale.exp());features=[];all_logits=[];all_masks=[];error=0.;identity_error=0.;native_self=[];conditional_self=[];patch_priors=[]
    for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        values=reader(pixels.cuda());features.append(values['native']);all_logits.append(scale*(values['local']@source.T));all_masks.append(values['occupied'])
        error=max(error,values['control_error']);identity_error=max(identity_error,values['identity_error']);native_self.append(values['native_self'].cpu());conditional_self.append(values['conditional_self'].cpu());patch_priors.append(values['patch_prior'])
        if batch%8==0:print('BATCH',split,batch,time.time()-start,flush=True)
    reader.close();native=torch.cat(features);local_logits=torch.cat(all_logits);masks=torch.cat(all_masks)
    assert torch.equal(native.cpu(),reference['native']);assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters());del model
    uniform=masks.double()/masks.sum(-1,keepdim=True)
    prior=torch.cat(patch_priors).double()*masks
    prior=prior/prior.sum(-1,keepdim=True)
    log_probs=local_logits.double().log_softmax(-1)
    def marginal(log_values,weights):
        return (log_values+weights.log()[:,:,None]).logsumexp(1)
    scores={'native':scale*(normalize(q.double(),dim=-1)@raw['source'].double().T),
            'uniform_raw_energy':marginal(local_logits.double(),uniform),
            'attention_raw_energy':marginal(local_logits.double(),prior),
            'uniform_posterior':marginal(log_probs,uniform),
            'attention_posterior':marginal(log_probs,prior)}
    for key in ['uniform_posterior','attention_posterior']:
        assert float((scores[key].exp().sum(-1)-1).abs().max())<1e-12
    old=torch.load(P/'local-cls-mass-v1'/(split+'-evidence.pt'),weights_only=True)
    replay_error=float((scores['uniform_raw_energy'].float().cpu()-old['scores']['mass_preserved_marginal'].float()).abs().max())
    assert replay_error<1e-5,replay_error
    base=load_model('cuda');outputs={};ids_by={}
    for name,s in scores.items():
        values,ids=s.double().topk(8,-1);p=torch.zeros_like(s,dtype=torch.float64).scatter_(1,ids,values.softmax(-1));ids_by[name]=ids
        outputs[name]=vector_query(base,q,p)
    # Exact public names are read only after every candidate output is fixed.
    words=json.loads((B/'words.json').read_text());canon=lambda s:re.sub('[^a-z0-9]','',s.lower());lookup={canon(w):i for i,w in enumerate(words)}
    truth=torch.tensor([lookup.get(canon(Path(p).parent.name),-1) for p in paths],device='cuda');covered=truth>=0
    local_rank=(local_logits>local_logits.gather(2,truth.clamp_min(0)[:,None,None].expand(-1,49,1))).sum(-1)
    best_rank=local_rank.masked_fill(~masks,10000).min(1).values
    missing=groups['covered_missing_top8'].cuda()
    diagnostic=dict(covered=int(covered.sum()),local_oracle_top1=float((best_rank[covered]==0).float().mean()),local_oracle_top8=float((best_rank[covered]<8).float().mean()),
                    native_missing_top8=int(missing.sum()),missing_recoverable_any_patch_top1=int((missing&(best_rank==0)).sum()),missing_recoverable_any_patch_top8=int((missing&(best_rank<8)).sum()),oracle_is_not_method=True)
    metric=per_query_metrics();results=[];saved={}
    for name,output in outputs.items():
        ap,pr,mk,pk=metric(output,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr);delta=ap-saved['native']['ap'];ids=ids_by[name]
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_mAP=float(delta.mean()),paired_query_se=float(delta.std()/len(delta)**.5),
                 top1=float((ids[:,0]==truth)[covered].float().mean()),top8=float((ids==truth[:,None]).any(-1)[covered].float().mean()),
                 groups={k:dict(count=int(m.sum()),mAP=float(ap[m].mean()),delta=float(delta[m].mean())) for k,m in groups.items()})
        results.append(row);print('RESULT',split,json.dumps(row),flush=True)
    torch.save(dict(results=saved,paths=paths,indices=ix,scores={k:v.cpu() for k,v in scores.items()},best_local_rank=best_rank.cpu(),occupied=masks.cpu()),O/(split+'-evidence.pt'))
    report=dict(split=split,sampled_queries=len(q),gallery=len(g),full_benchmark=False,diagnostic_only=True,results=results,patch_oracle=diagnostic,
                reconstruction_error=error,raw_energy_replay_error=replay_error,expectation_identity_error=identity_error,native_self_by_head=torch.cat(native_self).mean(0).tolist(),conditional_self_by_head=torch.cat(conditional_self).mean(0).tolist(),parameter_sha256=expected,coverage=coverage,protocol=protocol(),training=False,gradients=False,augmentation=False,ensemble=False,
                labels_input_to_features=False,labels_input_to_query=False,parameters_selected_on_unseen=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
