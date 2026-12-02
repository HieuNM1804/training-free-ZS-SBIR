"""Bounded pair-local replay audit; no outcome-based example selection."""
from pathlib import Path
import json,os,sys
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'pair-gate-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from gate_reader import GateReader
from native_posterior import NativePosterior
from pair_reader import pair_features,pair_scores,take


@torch.inference_mode()
def main(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    evidence=torch.load(O/(split+'-evidence.pt'),weights_only=True)
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    reader=GateReader(model)
    q,_=reader(next(iter(DataLoader(Images(evidence['paths'][:32]),batch_size=32))).cuda())
    g,_=reader(next(iter(DataLoader(Images(evidence['gallery_paths'][:32]),batch_size=32))).cuda())
    q={k:v.clone() for k,v in q.items()};g={k:v.clone() for k,v in g.items()}
    raw=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    bridge=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),raw['source'],100.)
    a=pair_scores(reader,bridge,take(q,slice(0,8)),g['gate'][:8],g['native'][:8])
    permutation=torch.arange(7,-1,-1,device='cuda')
    b=pair_scores(reader,bridge,take(q,permutation),g['gate'][permutation],g['native'][permutation]).flip((0,1))
    c=torch.cat([pair_scores(reader,bridge,take(q,slice(i,i+1)),g['gate'][:8],g['native'][:8]) for i in range(8)])
    own=pair_features(reader,take(q,slice(0,8)),q['gate'][:8])[torch.arange(8),torch.arange(8)]
    errors=dict(order=float((a-b).abs().max()),chunk=float((a-c).abs().max()),own_gate=float((own-q['native'][:8]).abs().max()),saved_scores=float((a.cpu()-evidence['score_preview'][:8,:8]).abs().max()))
    assert max(errors.values())<2e-5,errors
    reader.close()
    (O/(split+'-numerical-audit.json')).write_text(json.dumps(dict(split=split,examples='first8 queries and first8 photos; no labels',errors=errors),indent=2))
    print('NUMERICAL_AUDIT',split,errors,flush=True)


if __name__=='__main__':main(sys.argv[1])
