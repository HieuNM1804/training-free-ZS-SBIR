from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'value-reachability-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from diagnostics import per_query_metrics
from analysis import posterior,grouped
from reachability import Reader
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
    rp=P/'concept-roles-v1'/(split+'-evidence.pt');assert sha(rp)==deps['concept_roles'][split]
    e=torch.load(rp,weights_only=True,map_location='cpu')
    cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu');assert cache['paths']==e['paths']
    for n in ['constants.pt','raw-text-bank.pt','words.json']:assert sha(B/n)==cfg['assets'][n]
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    q=cache['native'].cuda();_,native_ids=(q.double()@bank['source'].double().T).topk(2,-1)
    truth=e['truth'];covered=truth>=0;correct=covered&(native_ids[:,0].cpu()==truth)
    rival=torch.where(correct,native_ids[:,1].cpu(),native_ids[:,0].cpu())
    direction=bank['source'][truth.clamp_min(0)].float()-bank['source'][rival].float();direction[~covered]=0
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    assert digest(model)==cfg['clip_parameter_sha256'];reader=Reader(model);parts={};observed={};errors={}
    for batch,pixels in enumerate(DataLoader(Images(e['paths']),batch_size=32,num_workers=2,shuffle=False)):
        lo=32*batch;hi=lo+len(pixels);features,obs,err=reader.read(pixels.cuda(),direction[lo:hi])
        assert torch.equal(features['native'].cpu(),cache['native'][lo:hi])
        for name,value in features.items():
            value[~covered[lo:hi]]=features['native'][~covered[lo:hi]];parts.setdefault(name,[]).append(value.cpu())
        for name,value in obs.items():observed.setdefault(name,[]).append(value.cpu())
        for name,value in err.items():errors[name]=max(errors.get(name,0.),value)
    reader.close();assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None for p in model.parameters())
    del reader,model
    features={k:torch.cat(v) for k,v in parts.items()};obs={k:torch.cat(v) for k,v in observed.items()}
    base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
    _,gallery,ql,gl,coverage=load_split(split);labels=ql[e['indices']]
    groups=dict(all=torch.ones(len(q),dtype=torch.bool),covered=covered,covered_correct=correct,covered_wrong=covered&~correct,uncovered=~covered)
    metric=per_query_metrics();results={};rows={};queries={};selection={}
    for name,feature in features.items():
        dense,ids,weights=posterior(feature.cuda(),bank['source'])
        query=base(q) if name=='native' else vector_query(base,q,dense)
        queries[name]=query.cpu();selection[name]=dict(ids=ids.cpu(),weights=weights.cpu())
        ap,precision,mk,pk=metric(query,gallery,labels,gl,split)
        results[name]=dict(ap=ap.cpu(),precision=precision.cpu())
        delta=results[name]['ap']-results['native']['ap']
        rows[name]=dict(mAP=float(ap.mean()),precision=float(precision.mean()),map_k=mk,p_k=pk,
            top1=float((ids.cpu()[covered,0]==truth[covered]).double().mean()),
            top8=float((ids.cpu()[covered]==truth[covered,None]).any(-1).double().mean()),
            delta={k:grouped(delta,labels,torch.arange(len(q)),mask) for k,mask in groups.items()})
        print('RESULT',split,name,float(ap.mean()),float(delta.mean()),flush=True)
    bounds={}
    for name in ['native_margin','bound','shared_bound','head_cosine','shared_cosine']:
        bounds[name]={}
        for group in ['covered','covered_correct','covered_wrong']:
            values=obs[name][groups[group]]
            bounds[name][group]=dict(count=len(values),positive=int((values>2e-5).sum()),negative=int((values< -2e-5).sum()),
                numerical_gray_zone=int((values.abs()<=2e-5).sum()),mean=float(values.double().mean()))
    torch.save(dict(results=results,observations=obs,selection=selection,labels=labels,truth=truth,rival=rival,
        groups=groups,indices=e['indices'],paths=e['paths']),O/(split+'-evidence.pt'))
    raw=O/(split+'-raw.pt');torch.save(dict(features=features,queries=queries),raw)
    report=dict(id='value-reachability-v1',split=split,queries=len(q),gallery=len(gallery),results=rows,bounds=bounds,
        errors=errors,parameter_sha256=cfg['clip_parameter_sha256'],parameters_unchanged=True,
        raw_remote=dict(path=str(raw),sha256=sha(raw),bytes=raw.stat().st_size),
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        diagnostic_only=True,deployable=False,full_benchmark=False,training=False,gradients=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
