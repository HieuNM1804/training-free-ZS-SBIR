from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'sibling-patch-components-v1';PRE=P/'sibling-state-interchange-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from diagnostics import per_query_metrics
from analysis import posterior,grouped
from construction import construct
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())[split]
    for suffix,h in deps.items():assert sha(PRE/(split+suffix))==h
    e=torch.load(PRE/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
    raw=torch.load(PRE/(split+'-raw.pt'),map_location='cpu',weights_only=True)
    lookup={int(j):i for i,j in enumerate(e['selected'])};pairs=e['pairs']
    bad=torch.tensor([lookup[int(j)] for j in pairs[:,2]]);good=torch.tensor([lookup[int(j)] for j in pairs[:,1]])
    states=raw['states'][11];del raw
    cfg=json.loads((B/'config.json').read_text())
    for name in ['raw-text-bank.pt','constants.pt','words.json']:assert sha(B/name)==cfg['assets'][name]
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    def digest():
        h=hashlib.sha256()
        for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    assert digest()==cfg['clip_parameter_sha256'];parts={};errors={}
    for lo in range(0,len(pairs),16):
        hi=min(lo+16,len(pairs));out,checks=construct(model.visual,states[:,bad[lo:hi]].cuda(),states[:,good[lo:hi]].cuda())
        for name,v in out.items():parts.setdefault(name,[]).append(v.cpu())
        for name,v in checks.items():errors[name]=max(errors.get(name,0.),v)
    features={k:torch.cat(v) for k,v in parts.items()}
    for name,old in [('native','bad'),('good_patches','good_patches')]:
        errors[name+'_endpoint']=float((features[name]-e['features'][11][old]).abs().max())
        assert errors[name+'_endpoint']<1e-5
        features[name]=e['features'][11][old]
    assert digest()==cfg['clip_parameter_sha256'] and all(p.grad is None and not p.requires_grad for p in model.parameters())
    del model
    bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
    _,gallery,_,gl,coverage=load_split(split);metric=per_query_metrics();results={};rows={};queries={}
    for name,feature in features.items():
        dense,ids,weights=posterior(feature.cuda(),bank['source'])
        query=vector_query(base,e['native'][bad].cuda(),dense);queries[name]=query.cpu();aps=[];prs=[]
        for i in range(len(pairs)):
            keep=torch.arange(len(gallery))!=pairs[i,0]
            ap,pr,_,_=metric(query[i:i+1],gallery[keep],e['labels'][i:i+1],gl[keep],split);aps.append(ap);prs.append(pr)
        ap=torch.cat(aps).cpu();precision=torch.cat(prs).cpu()
        if name in ['native','good_patches']:
            old='bad' if name=='native' else name
            assert torch.equal(ap,e['metrics'][11][old]['ap']) and torch.equal(precision,e['metrics'][11][old]['precision'])
        scores=(normalize(feature.double().cuda(),dim=-1)@bank['source'].double().T).cpu()
        margin=scores[torch.arange(len(pairs)),e['truth']]-scores[torch.arange(len(pairs)),e['rivals']]
        results[name]=dict(ap=ap,precision=precision,margin=margin,ids=ids.cpu(),weights=weights.cpu())
        delta=ap-results['native']['ap']
        rows[name]=dict(mAP=float(ap.mean()),precision=float(precision.mean()),margin=float(margin.mean()),
            top1=float((ids.cpu()[:,0]==e['truth']).double().mean()),
            top8=float((ids.cpu()==e['truth'][:,None]).any(-1).double().mean()),
            delta_AP=grouped(delta,e['labels'],pairs[:,0],torch.ones(len(pairs),dtype=torch.bool)))
        print('RESULT',split,name,float(ap.mean()),flush=True)
    effects={};summary={}
    for measure in ['ap','margin']:
        f={k:v[measure].double() for k,v in results.items()}
        v=dict(mean=(f['good_mean']-f['native']+f['good_patches']-f['good_deviation'])/2,
            deviation=(f['good_deviation']-f['native']+f['good_patches']-f['good_mean'])/2,
            interaction=f['good_patches']-f['good_mean']-f['good_deviation']+f['native'],total=f['good_patches']-f['native'])
        assert float((v['mean']+v['deviation']-v['total']).abs().max())<1e-12
        effects[measure]=v
        summary[measure]={k:grouped(t,e['labels'],pairs[:,0],torch.ones(len(pairs),dtype=torch.bool)) for k,t in v.items()}
    torch.save(dict(results=results,features=features,queries=queries,effects=effects,pairs=pairs,labels=e['labels'],
        truth=e['truth'],rivals=e['rivals']),O/(split+'-evidence.pt'))
    report=dict(id='sibling-patch-components-v1',split=split,pairs=len(pairs),results=rows,factorial=summary,
        errors=errors,dependencies=deps,parameter_sha256=cfg['clip_parameter_sha256'],parameters_unchanged=True,
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        diagnostic_only=True,deployable=False,full_benchmark=False,training=False,gradients=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
