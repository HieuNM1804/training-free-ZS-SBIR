from pathlib import Path
import sys,json,hashlib
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'canvas-response-diagnosis'
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'register-mechanism-audit'),str(P/'two-mechanism-feasibility')]
from native_clip import build_model
from dataset import Images
from pilot import digest

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);v=model.visual;states=[]
    handles=[b.register_forward_pre_hook(lambda m,a:states.append(a[0].clone())) for b in v.transformer.resblocks]
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    white=(torch.ones(4,3,224,224,device='cuda')-mean)/std
    model.encode_image(white);reference=states[:];states.clear()
    paths=json.loads((P/'public-vocabulary-control/sketchy_1.json').read_text())['selected_paths'][:4]
    x=torch.stack([Images(paths)[i] for i in range(4)]).cuda()
    native=normalize(model.encode_image(x).float(),dim=-1);natural=states[:]
    for h in handles:h.remove()
    delta=natural[0]-reference[0];errors=[]
    for i,b in enumerate(v.transformer.resblocks):
        blank_next=b(reference[i]);delta=b(reference[i]+delta)-blank_next
        target=b(natural[i]);errors.append(float((blank_next+delta-target).abs().max()))
    restored=normalize(v.ln_post((blank_next+delta)[0])@v.proj,dim=-1)
    final_error=float((restored-native).abs().max());assert max(errors)<1e-4 and final_error<2e-6
    words=json.loads((P/'words.json').read_text());bank=torch.load(P/'drawing.pt',weights_only=True).cuda();responses={}
    for name,value in [('white',1.),('gray',.5),('black',0.)]:
        canvas=(torch.full((1,3,224,224),value,device='cuda')-mean)/std
        feature=normalize(model.encode_image(canvas).float(),dim=-1)
        probability=(100*feature@bank.T).softmax(-1)[0];values,ids=probability.topk(10)
        responses[name]=dict(entropy=float(-(probability*probability.clamp_min(1e-30).log()).sum()),top_words=[dict(word=words[i],probability=float(a)) for i,a in zip(ids.tolist(),values.tolist())])
    after=digest(model);assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    out=dict(paths=paths,hidden_state_errors=errors,restored_output_error=final_error,canvas_responses=responses,parameters_before=before,parameters_after=after,gradients=False,training=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))

if __name__=='__main__':main()
