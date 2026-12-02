"""Fixed final-attention geometry controls; no layer or temperature search."""
from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'qk-geometry-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from qk_reader import QKGeometry,polar_default
from pearl_polar import _polar_unitary_newton_schulz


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
    # Verify the numerical subroutine against the pinned author's implementation.
    fixture=torch.arange(4*64*64,device='cuda',dtype=torch.float32).reshape(4,64,64).sin()
    solver_error=float((polar_default(fixture)-_polar_unitary_newton_schulz(fixture)).abs().max());assert solver_error==0.,solver_error
    reader=QKGeometry(model);features={};stats={};geometry=[];reconstruction=0.
    for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        outputs,statistics,geo,error=reader(pixels.cuda())
        for name,z in outputs.items():features.setdefault(name,[]).append(z.cpu())
        for name,z in statistics.items():stats.setdefault(name,[]).append(z.cpu())
        geometry.append(geo.cpu());reconstruction=max(reconstruction,error)
        if batch%8==0:print('BATCH',split,batch,round(time.time()-start,1),flush=True)
    reader.close();assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters());del model
    features={k:torch.cat(v).cuda() for k,v in features.items()};stats={k:torch.cat(v) for k,v in stats.items()};geometry=torch.cat(geometry)
    cached=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
    assert paths==cached['paths'] and torch.equal(features['native'].cpu(),cached['native'])
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    query=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    # Every candidate query exists before labels are used in diagnostics.
    outputs={name:query(z) for name,z in features.items()}
    words=json.loads((B/'words.json').read_text());canon=lambda s:re.sub('[^a-z0-9]','',s.lower());lookup={canon(w):i for i,w in enumerate(words)}
    truth=torch.tensor([lookup.get(canon(Path(p).parent.name),-1) for p in paths],device='cuda');covered=truth>=0
    metric=per_query_metrics();rows=[];saved={}
    for name,z in outputs.items():
        ap,pr,mk,pk=metric(z,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr);delta=ap-saved['native']['ap']
        s=normalize(features[name].double(),dim=-1)@bank['source'].double().T;ids=s.topk(8,-1).indices
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),
            paired_query_se=float(delta.std()/len(delta)**.5),top1=float((ids[:,0]==truth)[covered].float().mean()),
            top8=float((ids==truth[:,None]).any(-1)[covered].float().mean()),
            attention_by_head=stats[name].mean(0).tolist(),
            groups={k:dict(count=int(m.sum()),mAP=float(ap[m].mean()),delta=float(delta[m].mean())) for k,m in groups.items()})
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,sampled_queries=len(q),gallery=len(g),full_benchmark=False,diagnostic_only=True,results=rows,
        reconstruction_error=reconstruction,author_polar_replay_error=solver_error,geometry_by_head=geometry.mean(0).tolist(),
        geometry_names=['polar_frobenius_orth_error','svd_frobenius_orth_error','polar_rms_singular','centered_key_norm_ratio','numerical_rank_relative1e-6'],
        attention_names=['CLSself_mass','ink_mass','entropy'],parameter_sha256=expected,coverage=coverage,protocol=protocol(),
        training=False,gradients=False,augmentation=False,ensemble=False,parameters_selected_on_unseen=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,paths=paths,indices=ix,geometry=geometry,statistics=stats,features={k:v.cpu() for k,v in features.items()}),O/(split+'-evidence.pt'))
    print('COMPLETE',split,flush=True)


if __name__=='__main__':main(sys.argv[1])
