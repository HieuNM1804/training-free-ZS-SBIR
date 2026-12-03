"""Training-free natural-boundary mechanism audit on Kaggle only."""
from pathlib import Path
import hashlib, json, os, sys, time
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'continuity-diagnostic-v1'
sys.path.insert(0,str(B))
from native_clip import build_model
from image_data import Images
from reader import Reader, HIGH, LOW
from ports import select, connected, rotate_target


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def describe(x):
    x=x.double()
    if not x.numel():return dict(count=0,mean=None,se=None)
    return dict(count=x.numel(),mean=float(x.mean()),se=float(x.std()/x.numel()**.5),
                median=float(x.median()),positive_fraction=float((x>0).double().mean()))


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=json.loads((B/'config.json').read_text());expected=cfg['clip_parameter_sha256']
    cache_path=P/'layer-evidence-v1'/(split+'-sketch.pt')
    cache=torch.load(cache_path,weights_only=True,map_location='cpu');assert len(cache['paths'])==1024
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    assert digest(model)==expected
    reader=Reader(model);features={};measurements=[];selection=[];max_attention_error=0.
    for batch,pixels in enumerate(DataLoader(Images(cache['paths']),batch_size=32,num_workers=2,shuffle=False)):
        x=pixels.cuda();out,obs,chosen,error=reader(x,verify=batch==0)
        assert torch.equal(out['native'].cpu(),cache['native'][32*batch:32*batch+len(x)])
        raw=((x*reader.std+reader.mean)*255).round().to(torch.uint8).cpu()
        assert torch.equal(select(raw.flip(0)).flip(0),chosen)
        assert torch.equal(select(raw[:1]),chosen[:1])
        ps=(raw.float().mean(1)<128).unfold(1,32,32).unfold(2,32,32).reshape(-1,49,32,32)
        for i,(target,yes,no,*_) in enumerate(chosen.tolist()):
            if target<0:continue
            tr,tc=divmod(target,7)
            for n,initial in [(yes,True),(no,False)]:
                nr,nc=divmod(n,7);dr,dc=nr-tr,nc-tc;assert abs(dr)+abs(dc)==1
                assert connected(ps[i,target],ps[i,n],dr,dc)==initial
                for turns in [1,3]:assert not connected(ps[i,target].rot90(turns,(0,1)),ps[i,n],dr,dc)
        for turns in [1,3]:
            altered=rotate_target(raw,chosen,turns)
            assert torch.equal(rotate_target(altered,chosen,4-turns),raw)
            diff=(altered!=raw).unfold(2,32,32).unfold(3,32,32).any(dim=(1,4,5)).flatten(1)
            for i,row in enumerate(chosen):
                ids=diff[i].nonzero().flatten().tolist()
                assert not ids or ids==[int(row[0])]
        for k,v in out.items():features.setdefault(k,[]).append(v.cpu())
        measurements.append(obs.cpu());selection.append(chosen);max_attention_error=max(max_attention_error,error)
        if batch%8==0:print('BATCH',split,batch,round(time.time()-start,1),flush=True)
    reader.close();assert digest(model)==expected
    assert not torch.is_grad_enabled() and all(not p.requires_grad and p.grad is None for p in model.parameters())
    features={k:torch.cat(v) for k,v in features.items()};obs=torch.cat(measurements).double();chosen=torch.cat(selection)
    del reader,model
    valid=chosen[:,0]>=0;assert obs.shape==(1024,3,12,12,2)
    # All features and attention observations are fixed above; diagnostic labels below.
    roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True,map_location='cpu')
    assert roles['paths']==cache['paths'];correct=roles['ids'][:,0]==roles['truth'];covered=roles['truth']>=0
    reports={};contrasts={}
    for ci,name in [(1,'rotate90'),(2,'rotate270')]:
        change=obs[:,0]-obs[:,ci]
        delta=change[:,:,:,0]-change[:,:,:,1]
        high=torch.stack([delta[:,l,h] for l,h in HIGH],-1).mean(-1)
        low=torch.stack([delta[:,l,h] for l,h in LOW],-1).mean(-1)
        high_stat=describe(high[valid]);diff_stat=describe((high-low)[valid])
        passed=(int(valid.sum())>=128 and high_stat['mean']>0 and
                diff_stat['mean']>1.96*diff_stat['se'])
        reports[name]=dict(high=high_stat,low=describe(low[valid]),high_minus_low=diff_stat,
            high_correct=describe(high[valid&correct&covered]),high_wrong=describe(high[valid&~correct&covered]),
            high_heads=[dict(layer=l,head=h,**describe(delta[valid,l,h])) for l,h in HIGH],
            low_heads=[dict(layer=l,head=h,**describe(delta[valid,l,h])) for l,h in LOW],gate_passed=passed)
        contrasts[name]=dict(high=high,low=low,all_heads=delta)
    report=dict(id='continuity-diagnostic-v1',split=split,total_queries=1024,eligible=int(valid.sum()),
        excluded=int((~valid).sum()),results=reports,gate_passed=all(r['gate_passed'] for r in reports.values()),
        selected_ink_count_means=chosen[valid,3:].double().mean(0).tolist(),
        native_cache_exact=True,max_attention_reconstruction_error=max_attention_error,
        pixel_selection_batch_order_exact=True,all_connectivity_assertions=True,rotations_exactly_invert=True,
        parameters_unchanged=True,parameter_sha256=expected,input_sha256=sha(cache_path),
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        full_benchmark=False,training=False,gradients=False,inference_changed=False,seconds=time.time()-start)
    torch.save(dict(paths=cache['paths'],selection=chosen,observations=obs.float(),contrasts=contrasts,
                    native_correct=correct,covered=covered),O/(split+'-evidence.pt'))
    raw=O/(split+'-features.pt');torch.save(features,raw)
    report['raw_remote']=dict(path=str(raw),sha256=sha(raw),bytes=raw.stat().st_size)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    print('RESULT',json.dumps(report),flush=True);print('COMPLETE',split,flush=True)


if __name__=='__main__':main(sys.argv[1])
