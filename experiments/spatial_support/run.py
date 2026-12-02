"""Evaluate spatial causal controls with frozen, unchanged retrieval readouts."""
from pathlib import Path
import hashlib, json, os, re, sys, time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize

P=Path('/kaggle/working/clip-rank'); B=P/'baseline-k8-sum-branch/package'; O=P/'spatial-support-v1'
sys.path.insert(0,str(B)); os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split
from predict import load_model
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from images import Images, NAMES


def digest(model):
    h=hashlib.sha256()
    for parameter in model.parameters(): h.update(parameter.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split):
    start=time.time(); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    q,g,ql,gl,coverage=load_split(split); official=protocol()
    sample=torch.load(P/'last-block-causal-v1'/(split+'-features.pt'),weights_only=True)
    paths=sample['paths']; indices=sample['indices']; ql=ql[indices]
    config=json.loads((B/'config.json').read_text()); expected=config['clip_parameter_sha256']
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False); del ck
    assert digest(model)==expected
    features={name:[] for name in NAMES}; geometry=[]
    for batch,(conditions,stats) in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        for name in NAMES: features[name].append(normalize(model.encode_image(conditions[name].cuda()).float(),dim=-1))
        geometry.append(stats)
        if batch%8==0: print('BATCH',split,batch,time.time()-start,flush=True)
    features={name:torch.cat(rows) for name,rows in features.items()}; geometry=torch.cat(geometry)
    error=float((features['native'].cpu()-sample['features']['native']).abs().max()); assert error==0,error
    assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
    scale=float(model.logit_scale.exp()); del model
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    source=normalize(bank['source'].float(),dim=-1)
    baseline=load_model('cuda'); posterior=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),source,scale)
    # Labels are consulted only after every feature has been fixed.
    words=json.loads((B/'words.json').read_text()); canon=lambda x:re.sub('[^a-z0-9]','',x.lower())
    lookup={canon(word):i for i,word in enumerate(words)}
    truth=torch.tensor([lookup.get(canon(Path(path).parent.name),-1) for path in paths],device='cuda'); covered=truth>=0
    native_ids=(features['native']@source.T).topk(8).indices
    native_top1=native_ids[:,0]==truth; native_top8=(native_ids==truth[:,None]).any(-1)
    groups={'covered_top1':covered&native_top1,'covered_ranks2_8':covered&native_top8&~native_top1,'covered_missing_top8':covered&~native_top8,'uncovered':~covered}
    quartiles=torch.tensor_split(geometry[:,0].argsort(stable=True),4)
    metric=per_query_metrics(); results=[]; saved={}; correct={}
    for name in NAMES:
        z=features[name]; ids=(z@source.T).topk(8).indices; top1=ids[:,0]==truth; top8=(ids==truth[:,None]).any(-1)
        correct[name]=dict(top1=top1.cpu(),top8=top8.cpu())
        row=dict(condition=name,covered=int(covered.sum()),top1=float(top1[covered].float().mean()),top8=float(top8[covered].float().mean()),
                 fixed_top1=int((covered&~native_top1&top1).sum()),broke_top1=int((covered&native_top1&~top1).sum()),
                 recovered_missing_top8=int((covered&~native_top8&top8).sum()),lost_top8=int((covered&native_top8&~top8).sum()),retrieval={})
        for readout,method in [('baseline',baseline),('native_posterior',posterior)]:
            ap,pr,mk,pk=metric(method(z),g,ql,gl,split)
            saved[name+'-'+readout]=dict(ap=ap,precision=pr)
            ref=saved['native-'+readout]['ap']; delta=ap-ref
            row['retrieval'][readout]=dict(mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_mAP=float(delta.mean()),
                paired_query_se=float(delta.std(unbiased=True)/len(delta)**.5),
                groups={key:dict(count=int(mask.sum()),mAP=float(ap[mask.cpu()].mean()),delta=float(delta[mask.cpu()].mean())) for key,mask in groups.items()},
                support_quartiles=[dict(count=len(ix),mean_box_side=float(geometry[ix,0].mean()),mAP=float(ap[ix].mean()),delta=float(delta[ix].mean())) for ix in quartiles])
        results.append(row); print('RESULT',split,name,row['top1'],row['top8'],{key:val['mAP'] for key,val in row['retrieval'].items()},flush=True)
    torch.save(dict(features={n:z.cpu() for n,z in features.items()},results=saved,geometry=geometry,correct=correct,paths=paths,indices=indices),O/(split+'-evidence.pt'))
    report=dict(split=split,sampled_queries=len(paths),gallery=len(g),full_benchmark=False,diagnostic_only=True,results=results,coverage=coverage,protocol=official,
        native_feature_error=error,parameter_sha256=expected,training=False,gradients=False,augmentation_averaging=False,ensemble=False,
        labels_input_to_features=False,labels_input_to_query=False,parameters_selected_on_unseen=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2)); print('COMPLETE',split,flush=True)

if __name__=='__main__': main(sys.argv[1])
