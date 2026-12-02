"""Diagnostic component audit; sample metrics are never reported as full results."""
from pathlib import Path
import json,os,sys,torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'last-block-audit-v1'
B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split,_retrieval_metrics
from predict import load_model
from ablation_protocol import protocol
from readout import LastBlockReadout
from data import sample_paths,parameter_hash

@torch.inference_mode()
def main(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;official=protocol()
    q,g,ql,gl,coverage=load_split(split);paths,indices=sample_paths(split,coverage)
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256']
    assert parameter_hash(model)==expected
    reader=LastBlockReadout(model);features={n:[] for n in reader.names};stats={n:[] for n in reader.names};error=0.0
    for pixels in DataLoader(Images(paths),batch_size=128,num_workers=2,shuffle=False):
        values,measurements,difference=reader(pixels.cuda());error=max(error,difference)
        for name in reader.names:features[name].append(values[name]);stats[name].append(measurements[name])
    reader.close();features={n:torch.cat(v) for n,v in features.items()}
    native_error=float((features['native']-q[indices]).abs().max());assert native_error<2e-6
    baseline=load_model('cuda');results=[]
    for name in reader.names:
        query=baseline(features[name]);ap,pr,mk,pk=_retrieval_metrics(query,g,ql[indices],gl,split)
        measurement=torch.cat(stats[name]).mean(0)
        results.append(dict(component=name,mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,
            patch_similarity=float(measurement[0]),patch_cls_similarity=float(measurement[1]),
            patch_hidden_norm=float(measurement[2]),cls_hidden_norm=float(measurement[3])))
    assert parameter_hash(model)==expected and all(p.grad is None for p in model.parameters())
    report=dict(split=split,sampled_queries=len(paths),gallery=len(g),full_benchmark=False,
        selection='512 lowest path SHA256 values; no label or performance selection',
        indices=indices.tolist(),readout_native_error=error,cache_native_error=native_error,
        checkpoint_parameter_sha256=expected,results=results,protocol=official,
        training=False,gradients=False,augmentation=False,query_only=True)
    torch.save(dict(features={n:v.cpu() for n,v in features.items()},paths=paths),O/(split+'-features.pt'))
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main(sys.argv[1])
