"""Freeze all embeddings before diagnostic labels or retrieval outcomes are read."""
from pathlib import Path
import hashlib, json, os, re, sys, time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank'); B=P/'baseline-k8-sum-branch/package'; O=P/'affine-query-origin-v1'
sys.path.insert(0,str(B)); os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from affine_reader import AffineReader
from affine_sampling import photo_sample


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(x): return float(x.double().mean()) if x.numel() else None
def digest(model):
    h=hashlib.sha256()
    for p in model.parameters(): h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split):
    start=time.time(); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    config=json.loads((B/'config.json').read_text()); expected=config['clip_parameter_sha256']
    for name in ['raw-text-bank.pt','constants.pt','words.json']: assert sha(B/name)==config['assets'][name]
    cached_path=P/'layer-evidence-v1'/(split+'-sketch.pt')
    cached=torch.load(cached_path,weights_only=True,map_location='cpu')
    photo_paths,photo_features,photo_manifest=photo_sample(split)
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False); del ck
    assert digest(model)==expected
    reader=AffineReader(model); domains={}; errors={}; fixtures={}
    for domain,paths,reference in [('sketch',cached['paths'],cached['native']),('photo',photo_paths,photo_features)]:
        assert len(paths)==1024
        features={}; observations=[]; masks=[]
        for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
            values,stats,white,checks,fixture=reader(pixels.cuda(),verify=batch==0)
            prior=reference[32*batch:32*batch+len(pixels)]
            checks['native_cache']=float((values['native'].cpu()-prior).abs().max())
            assert checks['native_cache']<3e-6
            if domain=='sketch': assert torch.equal(values['native'].cpu(),prior)
            for k,v in values.items(): features.setdefault(k,[]).append(v.cpu())
            observations.append(stats.cpu()); masks.append(white.cpu())
            for k,v in checks.items(): errors[domain+'_'+k]=max(errors.get(domain+'_'+k,0.),v)
            if fixture is not None: fixtures[domain]=fixture
            if batch%8==0: print('BATCH',split,domain,batch,round(time.time()-start,1),flush=True)
        domains[domain]=dict(features={k:torch.cat(v) for k,v in features.items()},
                             observations=torch.cat(observations),white=torch.cat(masks),paths=paths)
    reader.close(); assert digest(model)==expected
    assert not torch.is_grad_enabled() and all(p.grad is None and not p.requires_grad for p in model.parameters())
    del reader,model
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    bridge=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    features=domains['sketch']['features']; outputs={k:bridge(v.cuda()) for k,v in features.items()}
    for k,v in features.items():
        errors[k+'_query_singleton']=float((outputs[k][:1]-bridge(v[:1].cuda())).abs().max())
        errors[k+'_query_order']=float((outputs[k]-bridge(v.flip(0).cuda()).flip(0)).abs().max())
        assert errors[k+'_query_singleton']<2e-6 and errors[k+'_query_order']<2e-6
    for domain,result in domains.items():
        text=bank['source' if domain=='sketch' else 'target'].double()
        result['predictions']={name:(normalize(v.cuda().double(),dim=-1)@text.T).topk(8,-1).indices.cpu()
                               for name,v in result['features'].items()}
    # Label boundary: all image features, text queries and predictions are now fixed.
    _,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True,map_location='cpu')
    assert sample['paths']==cached['paths']; ql=ql[sample['indices']]
    roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True,map_location='cpu')
    assert roles['paths']==cached['paths']
    assert torch.equal(domains['sketch']['predictions']['native'],roles['ids'])
    words=json.loads((B/'words.json').read_text()); canon=lambda s:re.sub('[^a-z0-9]','',s.lower())
    lookup={canon(w):i for i,w in enumerate(words)}
    recognition={}; observation_summary={}
    for domain,result in domains.items():
        names=[Path(p).parent.name for p in result['paths']]
        truth=torch.tensor([lookup.get(canon(c),-1) for c in names]); covered=truth>=0
        if domain=='sketch': assert torch.equal(truth,roles['truth'])
        result['truth']=truth
        native_correct=result['predictions']['native'][:,0]==truth; recognition[domain]={}
        for name,ids in result['predictions'].items():
            correct=ids[:,0]==truth
            recognition[domain][name]=dict(covered=int(covered.sum()),top1=mean(correct[covered]),
                top8=mean((ids[covered]==truth[covered,None]).any(-1)),
                corrected=int((correct&~native_correct&covered).sum()),broken=int((~correct&native_correct&covered).sum()),
                classes={c:dict(count=names.count(c),top1=mean(correct[torch.tensor([n==c for n in names])]),
                               covered=lookup.get(canon(c),-1)>=0) for c in sorted(set(names))})
        obs=result['observations'].double()
        observation_summary[domain]=dict(mean_per_layer_head=obs.mean(0).tolist(),
            mean_per_layer=obs.mean((0,2)).tolist(),
            final_correct=obs[covered&native_correct,-1].mean((0,1)).tolist(),
            final_wrong=obs[covered&~native_correct,-1].mean((0,1)).tolist(),
            all_layer_zero_fallbacks=int(obs[:,:,:,-1].sum()))
    shared=sorted(set(Path(p).parent.name for p in cached['paths']) & set(Path(p).parent.name for p in photo_paths))
    shared=[c for c in shared if lookup.get(canon(c),-1)>=0]
    macro={d:{name:sum(row['classes'][c]['top1'] for c in shared)/len(shared) for name,row in r.items()}
           for d,r in recognition.items()}
    metric=per_query_metrics(); rows=[]; saved={}
    for name,query in outputs.items():
        ap,pr,mk,pk=metric(query,g,ql,gl,split)
        saved[name]=dict(ap=ap,precision=pr)
        delta=ap-saved['native']['ap']; rec=recognition['sketch'][name]
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,
                 delta_native=float(delta.mean()),paired_se=float(delta.std()/1024**.5),
                 class_macro_delta=float(torch.stack([delta[ql==c].mean() for c in ql.unique()]).mean()),
                 top1_covered=rec['top1'],corrected=rec['corrected'],broken=rec['broken'])
        rows.append(row); print('RESULT',split,json.dumps(row),flush=True)
    ratio=domains['sketch']['observations'][:,-1,:,AffineReader.axes.index('origin_logit_rms_ratio')].mean(-1)
    bins=[]
    for ix in torch.tensor_split(ratio.argsort(stable=True),4):
        bins.append(dict(queries=len(ix),origin_ratio=mean(ratio[ix]),
            native_mAP=mean(saved['native']['ap'][ix]),
            primary_delta=mean(saved['remove_effective_origin_rms']['ap'][ix]-saved['native']['ap'][ix])))
    raw_path=O/(split+'-raw.pt'); torch.save(dict(domains=domains,outputs={k:v.cpu() for k,v in outputs.items()}),raw_path)
    compact={d:{k:v for k,v in r.items() if k!='features'} for d,r in domains.items()}
    torch.save(dict(domains=compact,results=saved,indices=sample['indices'],ratio_quartiles=bins),O/(split+'-evidence.pt'))
    report=dict(split=split,queries=1024,gallery=len(g),full_benchmark=False,diagnostic_only=True,
        results=rows,recognition=recognition,shared_covered_classes=shared,equal_shared_class_top1=macro,
        observation_axes=AffineReader.axes,observations=observation_summary,origin_ratio_quartiles=bins,
        errors=errors,fixtures=fixtures,native_cache_exact=True,parameter_sha256=expected,parameters_unchanged=True,
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        input_hashes=dict(sketch_cache=sha(cached_path),constants=sha(B/'constants.pt'),text_bank=sha(B/'raw-text-bank.pt'),photo_sample=photo_manifest),
        raw_remote=dict(path=str(raw_path),sha256=sha(raw_path),bytes=raw_path.stat().st_size),
        coverage=coverage,protocol=protocol(),training=False,gradients=False,augmentation=False,ensemble=False,inductive=True,
        seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2)); print('COMPLETE',split,flush=True)


if __name__=='__main__':main(sys.argv[1])
