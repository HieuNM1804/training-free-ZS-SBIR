"""Matched penultimate readout with and without the pretrained final block."""
from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'penultimate-local-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from predict import load_model
from ablation_protocol import protocol
from diagnostics import per_query_metrics
from vector_query import vector_query
from penultimate_reader import PenultimateLocal


def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    q,g,ql,gl,coverage=load_split(split);sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    ix=sample['indices'];q=q[ix];ql=ql[ix];paths=sample['paths'];groups=sample['groups']
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda');source=normalize(bank['source'].float(),dim=-1)
    scale=float(model.logit_scale.exp());assert scale==100.
    reader=PenultimateLocal(model);native=[];scores={};local_ids={};masks=[];checks={};self_mass=[]
    for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        out=reader(pixels.cuda(),verify=batch==0);native.append(out['native'].cpu());masks.append(out['occupied'].cpu());self_mass.append(out['self_mass'].cpu())
        for key,value in out['checks'].items():checks[key]=max(checks.get(key,0.),value)
        for name,feature in out['features'].items():
            logits=scale*(feature@source.T)
            prior=out['priors'][name].double()*out['occupied'];prior=prior/prior.sum(-1,keepdim=True)
            pooled=(logits.double().log_softmax(-1)+prior.double().clamp_min(1e-300).log()[:,:,None]).logsumexp(1)
            scores.setdefault(name,[]).append(pooled.cpu());local_ids.setdefault(name,[]).append(logits.topk(8,-1).indices.cpu())
        if batch%8==0:print('BATCH',split,batch,round(time.time()-start,1),flush=True)
    reader.close();assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters());del model
    cached=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
    assert paths==cached['paths'] and torch.equal(torch.cat(native),cached['native'])
    scores={'native':scale*(normalize(q.double(),dim=-1)@bank['source'].double().T),**{k:torch.cat(v).cuda() for k,v in scores.items()}}
    base=load_model('cuda');outputs={};ids_by={}
    for name,s in scores.items():
        value,ids=s.topk(8,-1);p=torch.zeros_like(s).scatter_(1,ids,value.softmax(-1));outputs[name]=vector_query(base,q,p);ids_by[name]=ids
    # Labels enter only after deployable outputs are fixed.
    words=json.loads((B/'words.json').read_text());canon=lambda s:re.sub('[^a-z0-9]','',s.lower());lookup={canon(w):i for i,w in enumerate(words)}
    truth=torch.tensor([lookup.get(canon(Path(p).parent.name),-1) for p in paths]);covered=truth>=0;mask=torch.cat(masks)
    oracle={}
    for name,parts in local_ids.items():
        ids=torch.cat(parts);top1=((ids[:,:,0]==truth[:,None])&mask).any(-1);top8=((ids==truth[:,None,None]).any(-1)&mask).any(-1)
        missing=groups['covered_missing_top8']
        oracle[name]=dict(covered=int(covered.sum()),any_patch_top1=float(top1[covered].float().mean()),any_patch_top8=float(top8[covered].float().mean()),missing_recovered_top1=int((missing&top1).sum()),missing_recovered_top8=int((missing&top8).sum()),oracle_is_not_method=True)
    metric=per_query_metrics();rows=[];saved={}
    for name,z in outputs.items():
        ap,pr,mk,pk=metric(z,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr);delta=ap-saved['native']['ap'];ids=ids_by[name].cpu()
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),
            paired_query_se=float(delta.std()/len(delta)**.5),top1=float((ids[:,0]==truth)[covered].float().mean()),top8=float((ids==truth[:,None]).any(-1)[covered].float().mean()),
            groups={k:dict(count=int(m.sum()),mAP=float(ap[m].mean()),delta=float(delta[m].mean())) for k,m in groups.items()})
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    previous=json.loads((P/'local-cls-posterior-v1'/(split+'.json')).read_text())
    old=next(r['mAP'] for r in previous['results'] if r['condition']=='attention_posterior')
    new=next(r['mAP'] for r in rows if r['condition']=='final_local')
    checks['previous_final_local_map_error']=abs(new-old);assert abs(new-old)<1e-4,(new,old)
    report=dict(split=split,sampled_queries=len(q),gallery=len(g),full_benchmark=False,diagnostic_only=True,results=rows,local_oracle=oracle,checks=checks,
        self_mass_by_layer_head=torch.cat(self_mass).mean(0).tolist(),parameter_sha256=expected,coverage=coverage,protocol=protocol(),training=False,gradients=False,augmentation=False,
        ensemble=False,parameters_selected_on_unseen=False,labels_input_to_method=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,paths=paths,indices=ix,scores={k:v.cpu() for k,v in scores.items()},self_mass=torch.cat(self_mass),occupied=mask),O/(split+'-evidence.pt'))
    print('COMPLETE',split,flush=True)


if __name__=='__main__':main(sys.argv[1])
