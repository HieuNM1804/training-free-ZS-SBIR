from pathlib import Path
import sys,json,time,hashlib
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'zero-sbir-control'
sys.path[:0]=[str(O),str(P/'contour-occupancy'),str(P/'residual-evidence-audit')]
import data
from native_clip import build_model
from views import Views
from voting import Voter,fixture

def digest(m):
    h=hashlib.sha256()
    for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,labels,cache=data.load('sketch',classes)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True);sel=old['selected'][:256]
    chosen=[paths[i] for i in sel.tolist()];dataset=Views(chosen);checks=dataset.fixture();checks.update(fixture())
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);voter=Voter(torch.load(P/'drawing.pt',weights_only=True).cuda())
    loader=torch.utils.data.DataLoader(dataset,batch_size=1,num_workers=4)
    features=[];outputs=[];diagnostics=[];crops=[]
    for index,(images,coordinates) in enumerate(loader):
        f=normalize(model.encode_image(images[0].cuda()),dim=-1)
        output,diag=voter(f);features.append(f.cpu());outputs.append({k:v.cpu() for k,v in output.items()});diagnostics.append(diag);crops.append(coordinates[0])
        if index==0:
            separate=normalize(model.encode_image(images[0,:1].cuda()),dim=-1)
            error=float((f[:1]-separate).abs().max());checks['standard_batch_error']=error;assert error<2e-6
        if index%32==0:print(split,index,flush=True)
    after=digest(model);assert before==after and all(p.grad is None for p in model.parameters())
    torch.save(dict(selected=sel,labels=labels[sel],features=torch.stack(features),outputs={k:torch.stack([r[k] for r in outputs]) for k in outputs[0]},diagnostics=diagnostics,crops=torch.stack(crops)),O/(split+'-features.pt'))
    report=dict(selected_paths=chosen,checks=checks,parameter_hash_before=before,parameter_hash_after=after,seconds=time.time()-start,tied_queries=sum(d['event']['tied'] for d in diagnostics),fallback_events=voter.events,gradients=False,training=False)
    (O/(split+'-features.json')).write_text(json.dumps(report,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
