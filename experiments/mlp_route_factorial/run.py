"""Freeze six forward interventions before reading labels; official retrieval follows."""
from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'mlp-route-factorial-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from photo_sampling import photo_sample
from reader import Reader


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def describe(values,labels,mask=None):
    if mask is not None:values=values[mask];labels=labels[mask]
    values=values.double()
    if not len(values):return dict(count=0,mean=None,class_macro=None,class_se=None)
    by_class=torch.stack([values[labels==c].mean() for c in labels.unique()])
    return dict(count=len(values),mean=float(values.mean()),positive_fraction=float((values>0).double().mean()),
                class_macro=float(by_class.mean()),classes=len(by_class),class_se=float(by_class.std()/len(by_class)**.5) if len(by_class)>1 else None)


def factorial(f,labels,masks):
    f11=f['native'].double();f01=f['remove_mlp_from_qk'].double();f10=f['remove_mlp_from_v'].double();f00=f['remove_mlp_from_qkv'].double()
    qk=.5*((f10-f00)+(f11-f01));value=.5*((f01-f00)+(f11-f10));interaction=f11-f10-f01+f00
    error=float((qk+value-(f11-f00)).abs().max());assert error<1e-12,error
    effects=dict(qk=qk,value=value,interaction=interaction,total=f11-f00)
    return {name:{group:describe(v,labels,mask) for group,mask in masks.items()} for name,v in effects.items()},effects,error


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
    for name in ['raw-text-bank.pt','constants.pt','words.json']:assert sha(B/name)==cfg['assets'][name]
    cachepath=P/'layer-evidence-v1'/(split+'-sketch.pt');cache=torch.load(cachepath,weights_only=True,map_location='cpu')
    photo_paths,photo_native,photo_manifest=photo_sample(split)
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck;assert digest(model)==cfg['clip_parameter_sha256']
    reader=Reader(model);domains={};errors={}
    for domain,paths,reference in [('sketch',cache['paths'],cache['native']),('photo',photo_paths,photo_native)]:
        assert len(paths)==1024;features={};stats=[]
        for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
            output,obs,checks=reader(pixels.cuda(),verify=batch==0)
            checks['native_cache']=float((output['native'].cpu()-reference[32*batch:32*(batch+1)]).abs().max())
            assert checks['native_cache']<1e-5
            if domain=='sketch':assert checks['native_cache']==0.
            for k,v in output.items():features.setdefault(k,[]).append(v.cpu())
            stats.append(obs.cpu())
            for k,v in checks.items():errors[domain+'_'+k]=max(errors.get(domain+'_'+k,0.),v)
            if batch%16==0:print('ENCODE',split,domain,batch,round(time.time()-start,1),flush=True)
        domains[domain]=dict(features={k:torch.cat(v) for k,v in features.items()},stats=torch.cat(stats),paths=paths)
    reader.close();assert digest(model)==cfg['clip_parameter_sha256'];assert not torch.is_grad_enabled() and all(p.grad is None and not p.requires_grad for p in model.parameters())
    del reader,model
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    bridge=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    outputs={k:bridge(v.cuda()) for k,v in domains['sketch']['features'].items()}
    for k,v in domains['sketch']['features'].items():
        errors[k+'_query_singleton']=float((outputs[k][:1]-bridge(v[:1].cuda())).abs().max())
        errors[k+'_query_order']=float((outputs[k]-bridge(v.flip(0).cuda()).flip(0)).abs().max())
        assert errors[k+'_query_singleton']<2e-6 and errors[k+'_query_order']<2e-6
    for domain,result in domains.items():
        text=bank['source' if domain=='sketch' else 'target'].double()
        result['scores']={k:(normalize(v.cuda().double(),dim=-1)@text.T).cpu() for k,v in result['features'].items()}
        result['predictions']={k:v.topk(8,-1).indices for k,v in result['scores'].items()}
    # Label boundary. No labels or cohort information enter the reader or query builder.
    rp=P/'concept-roles-v1'/(split+'-evidence.pt');assert sha(rp)==deps['concept_roles'][split]
    roles=torch.load(rp,weights_only=True,map_location='cpu');assert roles['paths']==cache['paths']
    _,g,ql,gl,coverage=load_split(split);ql=ql[roles['indices']]
    assert torch.equal(domains['sketch']['predictions']['native'],roles['ids'])
    words=json.loads((B/'words.json').read_text());canon=lambda s:re.sub('[^a-z0-9]','',s.lower());lookup={canon(w):i for i,w in enumerate(words)}
    recognition={};mechanism={};margin_vectors={};masks={}
    for domain,result in domains.items():
        names=[Path(p).parent.name for p in result['paths']];classes=sorted(set(names));labels=torch.tensor([classes.index(c) for c in names])
        truth=torch.tensor([lookup.get(canon(c),-1) for c in names]);covered=truth>=0;native_correct=covered&(result['predictions']['native'][:,0]==truth)
        if domain=='sketch':assert torch.equal(truth,roles['truth'])
        result['truth']=truth;result['labels']=labels;masks[domain]=dict(all=torch.ones(1024,dtype=torch.bool),covered=covered,covered_correct=native_correct,covered_wrong=covered&~native_correct,uncovered=~covered)
        recognition[domain]={}
        for name,ids in result['predictions'].items():
            correct=covered&(ids[:,0]==truth)
            recognition[domain][name]=dict(covered=int(covered.sum()),top1=float(correct[covered].double().mean()),
                top8=float((ids[covered]==truth[covered,None]).any(-1).double().mean()),
                corrected=int((covered&correct&~native_correct).sum()),broken=int((covered&~correct&native_correct).sum()),
                class_macro=describe(correct.double(),labels,covered)['class_macro'])
        ix=covered.nonzero().flatten();t=truth[ix];scores0=result['scores']['native'][ix].clone();scores0[torch.arange(len(ix)),t]=-torch.inf;rival=scores0.argmax(-1)
        margins={k:v[ix,t]-v[ix,rival] for k,v in result['scores'].items()}
        groups={k:mask[ix] for k,mask in masks[domain].items() if k!='uncovered'}
        summary,effects,identity=factorial(margins,labels[ix],groups)
        margin_vectors[domain]=dict(indices=ix,rival=rival,truth=t,margins=margins,effects=effects)
        obs=result['stats'].double();mechanism[domain]=dict(margin_factorial=summary,factorial_identity_error=identity,
            attention_axes=Reader.axes,attention_mean_per_head=obs.mean(0).tolist(),attention_mean=obs.mean((0,1)).tolist(),
            attention_native_correct=obs[native_correct].mean((0,1)).tolist(),attention_native_wrong=obs[covered&~native_correct].mean((0,1)).tolist(),
            zero_rms_fallbacks=int(obs[:,:,Reader.axes.index('zero_rms_fallback')].sum()))
    metric=per_query_metrics();saved={};rows=[]
    for name,query in outputs.items():
        ap,pr,mk,pk=metric(query,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr)
        if name=='native':
            audit=json.loads((O/'reference-audit.json').read_text())[split]
            errors['historical_roles_max_AP_difference']=float((ap.cpu()-roles['results']['native']['ap']).abs().max())
            errors['same_cache_native_mAP_replay']=abs(float(ap.mean())-audit['variants']['native_batch32']['mAP'])
            assert errors['same_cache_native_mAP_replay']==0.
        delta=ap-saved['native']['ap'];delta_cpu=delta.cpu();rec=recognition['sketch'][name]
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,
            delta_native=float(delta.mean()),class_macro_delta=describe(delta_cpu,ql)['class_macro'],
            top1_covered=rec['top1'],corrected=rec['corrected'],broken=rec['broken'],
            cohort_delta={group:describe(delta_cpu,ql,mask) for group,mask in masks['sketch'].items()})
        rows.append(row);print('RESULT',split,json.dumps({k:v for k,v in row.items() if k!='cohort_delta'}),flush=True)
    ap_summary,ap_effects,identity=factorial({k:v['ap'].cpu() for k,v in saved.items()},ql,masks['sketch']);mechanism['retrieval']=dict(factorial=ap_summary,identity_error=identity)
    indexed={r['condition']:r for r in rows};primary=indexed['remove_mlp_from_qk']
    passed=(primary['delta_native']>0 and primary['class_macro_delta']>0 and primary['corrected']>primary['broken'] and
            indexed['remove_mlp_from_qk_rms']['delta_native']>0 and indexed['remove_mlp_from_v']['delta_native']<=0)
    rawpath=O/(split+'-raw.pt');torch.save(dict(domains=domains,outputs={k:v.cpu() for k,v in outputs.items()}),rawpath)
    torch.save(dict(results={k:{n:t.cpu() for n,t in v.items()} for k,v in saved.items()},indices=roles['indices'],labels=ql,paths=cache['paths'],
        margins=margin_vectors,ap_effects=ap_effects,groups=masks,truth={d:r['truth'] for d,r in domains.items()},
        predictions={d:r['predictions'] for d,r in domains.items()},domain_labels={d:r['labels'] for d,r in domains.items()},stats={d:r['stats'] for d,r in domains.items()}),O/(split+'-evidence.pt'))
    report=dict(id='mlp-route-factorial-v1',split=split,queries=1024,gallery=len(g),results=rows,gate_passed=passed,
        recognition=recognition,mechanism=mechanism,errors=errors,coverage=coverage,protocol=protocol(),
        input_sha256=dict(query_cache=sha(cachepath),concept_roles=deps['concept_roles'][split],photo_sample=photo_manifest),
        parameter_sha256=cfg['clip_parameter_sha256'],parameters_unchanged=True,
        raw_remote=dict(path=str(rawpath),bytes=rawpath.stat().st_size,sha256=sha(rawpath)),
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        full_benchmark=False,diagnostic_only=True,inductive=True,training=False,gradients=False,augmentation=False,ensemble=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,'GATE',passed,flush=True)


if __name__=='__main__':main(sys.argv[1])
