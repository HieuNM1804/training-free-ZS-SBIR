from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'sibling-state-interchange-v1';PRE=P/'paired-reference-semantics-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from diagnostics import per_query_metrics
from analysis import posterior,grouped
from extraction import choose,extract,digest
from reader import Reader
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())[split]
    for suffix,h in deps.items():assert sha(PRE/(split+suffix))==h
    for name in ['raw-text-bank.pt','constants.pt','words.json']:assert sha(B/name)==cfg['assets'][name]
    e=torch.load(PRE/(split+'-evidence.pt'),weights_only=True,map_location='cpu');pairs=choose(e)
    selected=pairs[:,1:].flatten().unique(sorted=True);lookup={int(j):i for i,j in enumerate(selected)}
    good=torch.tensor([lookup[int(j)] for j in pairs[:,1]]);bad=torch.tensor([lookup[int(j)] for j in pairs[:,2]])
    cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu')
    assert e['paths']==cache['paths'];print('PAIRS',split,len(pairs),flush=True)
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    assert digest(model)==cfg['clip_parameter_sha256'];reader=Reader(model)
    states,native,paths=extract(reader,cache,selected)
    assert paths==[cache['paths'][j] for j in selected.tolist()]
    assert torch.equal(states[0][:1,good],states[0][:1,bad])
    errors={};decoded={}
    for layer in range(13):
        parts={};error=0.
        for lo in range(0,len(pairs),16):
            hi=min(lo+16,len(pairs));out=reader.interchange(states[layer][:,bad[lo:hi]].cuda(),states[layer][:,good[lo:hi]].cuda(),layer)
            for k,v in out.items():parts.setdefault(k,[]).append(v.cpu())
        outputs={k:torch.cat(v) for k,v in parts.items()}
        for name,index in [('bad',bad),('good',good)]:
            error=max(error,float((outputs[name]-native[index]).abs().max()));outputs[name]=native[index]
        if layer in [0,12]:
            identity=dict(good_cls=bad,good_patches=good) if layer==0 else dict(good_cls=good,good_patches=bad)
            for name,index in identity.items():
                error=max(error,float((outputs[name]-native[index]).abs().max()));outputs[name]=native[index]
        assert error<1e-5,(layer,error);errors[str(layer)]=error;decoded[layer]=outputs
        print('SUFFIX',split,layer,error,flush=True)
    assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None and not p.requires_grad for p in model.parameters())
    del reader,model
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    base=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    _,gallery,ql,gl,coverage=load_split(split);labels=e['labels'][pairs[:,2]];truth=e['truth'][pairs[:,2]]
    assert torch.equal(e['labels'][pairs[:,1]],labels)
    rivals=e['selection']['native_dense_replay']['ids'][pairs[:,2],0];metric=per_query_metrics()
    all_query={};all_metrics={};rows=[];endpoints={};effects={}
    for layer,features in decoded.items():
        layer_metrics={};layer_queries={}
        for condition,feature in features.items():
            dense,ids,weights=posterior(feature.cuda(),bank['source'])
            query=vector_query(base,native[bad].cuda(),dense);layer_queries[condition]=query.cpu()
            if condition in endpoints:ap,precision=endpoints[condition]
            else:
                aps=[];prs=[]
                for i in range(len(pairs)):
                    keep=torch.arange(len(gallery))!=pairs[i,0]
                    a,b,mk,pk=metric(query[i:i+1],gallery[keep],labels[i:i+1],gl[keep],split);aps.append(a);prs.append(b)
                ap=torch.cat(aps).cpu();precision=torch.cat(prs).cpu()
                if condition in ['bad','good']:endpoints[condition]=(ap,precision)
            scores=(normalize(feature.double().cuda(),dim=-1)@bank['source'].double().T).cpu()
            margin=scores[torch.arange(len(pairs)),truth]-scores[torch.arange(len(pairs)),rivals]
            layer_metrics[condition]=dict(ap=ap,precision=precision,margin=margin,ids=ids.cpu(),weights=weights.cpu())
        masks=dict(all=torch.ones(len(pairs),dtype=torch.bool),donor_helps_AP=endpoints['good'][0]>endpoints['bad'][0])
        summaries={};layer_effects={}
        for measure in ['ap','margin']:
            f={k:v[measure].double() for k,v in layer_metrics.items()}
            values=dict(cls=(f['good_cls']-f['bad']+f['good']-f['good_patches'])/2,
                patches=(f['good_patches']-f['bad']+f['good']-f['good_cls'])/2,
                interaction=f['good']-f['good_cls']-f['good_patches']+f['bad'],total=f['good']-f['bad'])
            assert float((values['cls']+values['patches']-values['total']).abs().max())<1e-12
            layer_effects[measure]=values
            summaries[measure]={k:{group:grouped(v,labels,pairs[:,0],mask) for group,mask in masks.items()} for k,v in values.items()}
        conditions={}
        for name,result in layer_metrics.items():
            conditions[name]=dict(mAP=float(result['ap'].mean()),precision=float(result['precision'].mean()),
                margin=float(result['margin'].mean()),top1=float((result['ids'][:,0]==truth).double().mean()),
                top8=float((result['ids']==truth[:,None]).any(-1).double().mean()),
                delta_AP=grouped(result['ap']-endpoints['bad'][0],labels,pairs[:,0],masks['all']))
        rows.append(dict(boundary=layer,conditions=conditions,factorial=summaries))
        all_metrics[layer]=layer_metrics;all_query[layer]=layer_queries;effects[layer]=layer_effects
        print('LAYER',split,layer,json.dumps({k:v['mAP'] for k,v in conditions.items()}),flush=True)
    torch.save(dict(metrics=all_metrics,effects=effects,pairs=pairs,selected=selected,paths=paths,labels=labels,truth=truth,
        rivals=rivals,source_paths=[e['photo_paths'][int(j)] for j in pairs[:,0]],native=native,features=decoded),O/(split+'-evidence.pt'))
    raw=O/(split+'-raw.pt');torch.save(dict(states=states,queries=all_query),raw)
    report=dict(id='sibling-state-interchange-v1',split=split,pairs=len(pairs),classes=int(labels.unique().numel()),
        donor_helpful_AP=int((endpoints['good'][0]>endpoints['bad'][0]).sum()),results=rows,native_suffix_errors=errors,
        parameter_sha256=cfg['clip_parameter_sha256'],parameters_unchanged=True,dependencies=deps,
        raw_remote=dict(path=str(raw),sha256=sha(raw),bytes=raw.stat().st_size),
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        diagnostic_only=True,deployable=False,full_benchmark=False,training=False,gradients=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
