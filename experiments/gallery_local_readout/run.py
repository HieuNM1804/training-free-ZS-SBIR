"""Hold sketch-to-text queries fixed while diagnosing the gallery representation."""
from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'gallery-local-readout-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from predict import load_model
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from vector_query import vector_query
from gallery_reader import GalleryLocalCLS
from score_metrics import score_metrics


def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    q,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    ix=sample['indices'];q=q[ix];ql=ql[ix];groups=sample['groups']
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    reference=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    native_query=reference(q)
    # Only the explicit oracle branch below uses class names. It is not a method.
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    words=json.loads((B/'words.json').read_text());canon=lambda s:re.sub('[^a-z0-9]','',s.lower())
    lookup={canon(w):i for i,w in enumerate(words)}
    truth=torch.tensor([lookup.get(canon(classes[i]),-1) for i in ql.tolist()],device='cuda')
    covered=truth>=0
    scores=normalize(q.double(),dim=-1)@normalize(bank['source'].double(),dim=-1).T
    values,ids=scores.topk(8,-1);p=torch.zeros_like(scores).scatter_(1,ids,(100*values).softmax(-1))
    p[covered]=0;p[covered,truth[covered]]=1
    oracle_query=vector_query(load_model('cuda'),q,p)
    queries=normalize(torch.cat([native_query,oracle_query]),dim=-1);n=len(q)
    # Recover exactly the gallery order already audited by load_split.
    root=P/('tuberlin' if split=='tuberlin' else 'sketchy');gallery_paths=[]
    for shard in range(4):
        names,_,extra=torch.load(root/f'tu-photo-{shard}.pt',weights_only=True)
        assert extra is None
        gallery_paths.extend(name for name in names if Path(name).parent.name in classes)
    assert len(gallery_paths)==len(g)
    assert hashlib.sha256('\n'.join(gallery_paths).encode()).hexdigest()==coverage['photo']['path_sha256']
    names=['local_prior_mean','local_uniform_marginal','local_attention_marginal','local_max']
    all_scores={name:torch.empty(2*n,len(g),dtype=torch.float32) for name in names}
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    scale=float(model.logit_scale.exp());assert scale==100.
    reader=GalleryLocalCLS(model)
    errors=dict(reconstruction=0.,expectation=0.,cache_absolute=0.,cache_cosine=0.);self_mass=[]
    for batch,pixels in enumerate(DataLoader(Images(gallery_paths),batch_size=32,num_workers=2,shuffle=False)):
        lo=batch*32;hi=lo+len(pixels);out=reader(pixels.cuda());local=out['local'];prior=out['prior']
        errors['reconstruction']=max(errors['reconstruction'],out['control_error'])
        errors['expectation']=max(errors['expectation'],out['identity_error'])
        errors['cache_absolute']=max(errors['cache_absolute'],float((out['native']-g[lo:hi]).abs().max()))
        errors['cache_cosine']=max(errors['cache_cosine'],float((1-(out['native']*g[lo:hi]).sum(-1)).abs().max()))
        assert errors['cache_absolute']<1e-5 and errors['cache_cosine']<1e-6,errors
        self_mass.append(out['self_mass'].cpu())
        dots=(queries@local.reshape(-1,512).T).reshape(2*n,hi-lo,49)
        local_mean=normalize((local*prior[:,:,None]).sum(1),dim=-1)
        all_scores['local_prior_mean'][:,lo:hi]=(queries@local_mean.T).cpu()
        all_scores['local_uniform_marginal'][:,lo:hi]=((scale*dots).logsumexp(-1)/scale-torch.log(dots.new_tensor(49.))/scale).cpu()
        all_scores['local_attention_marginal'][:,lo:hi]=((scale*dots+prior.log()[None]).logsumexp(-1)/scale).cpu()
        all_scores['local_max'][:,lo:hi]=dots.max(-1).values.cpu()
        if batch%64==0:print('GALLERY',split,hi,len(g),round(time.time()-start,1),errors,flush=True)
    reader.close();assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters());del model
    metric=per_query_metrics();precomputed=score_metrics();rows=[];saved={}
    # Check that the metric adapter reproduces the official cosine path.
    identity_scores=torch.stack([torch.nn.functional.cosine_similarity(z[None],g).cpu() for z in native_query[:8]])
    a0,p0,m0,k0=metric(native_query[:8],g,ql[:8],gl,split)
    a1,p1,m1,k1=precomputed(identity_scores,g,ql[:8],gl,split)
    assert torch.equal(a0,a1) and torch.equal(p0,p1) and (m0,k0)==(m1,k1)
    for branch,query,sl in [('native_query',native_query,slice(0,n)),('covered_name_oracle',oracle_query,slice(n,2*n))]:
        ap,pr,mk,pk=metric(query,g,ql,gl,split);base_ap=ap
        conditions=[('native_gallery',ap,pr,mk,pk)]
        for name,s in all_scores.items():
            assert torch.isfinite(s).all() and float(s.abs().max())<=1.00001
            conditions.append((name,*precomputed(s[sl],g,ql,gl,split)))
        for name,ap,pr,mk,pk in conditions:
            delta=ap-base_ap;key=branch+'/'+name;saved[key]=dict(ap=ap,precision=pr)
            row=dict(query=branch,condition=name,oracle=branch!='native_query',mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,
                delta_same_query_native_gallery=float(delta.mean()),paired_query_se=float(delta.std()/len(delta)**.5),
                groups={k:dict(count=int(m.sum()),mAP=float(ap[m].mean()),delta=float(delta[m].mean())) for k,m in groups.items()})
            rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    torch.save(dict(results=saved,indices=ix,paths=sample['paths'],gallery_paths=gallery_paths,self_mass=torch.cat(self_mass)),O/(split+'-evidence.pt'))
    report=dict(split=split,sampled_queries=n,gallery=len(g),full_benchmark=False,diagnostic_only=True,results=rows,
        errors=errors,official_metric_adapter_exact=True,parameter_sha256=expected,coverage=coverage,protocol=protocol(),
        training=False,gradients=False,augmentation=False,ensemble=False,parameters_selected_on_unseen=False,
        gallery_population_statistics=False,gallery_vocabulary=False,oracle_is_not_method=True,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)


if __name__=='__main__':main(sys.argv[1])
