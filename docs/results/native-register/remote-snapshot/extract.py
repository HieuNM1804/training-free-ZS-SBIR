from pathlib import Path
import sys,json,hashlib,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'native-register-recycling'
sys.path[:0]=[str(O),str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'register-mechanism-audit')]
import data
from native_clip import build_model
from dataset import Images
from reader import Reader,fixture

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,labels,cache=data.load('sketch',classes)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True);sel=old['selected'][:256]
    chosen=[paths[i] for i in sel.tolist()]
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    reference=P/'kurtotic-register-control'
    previous=torch.load(reference/(split+'-features.pt'),weights_only=True)
    prior=json.loads((reference/(split+'-features.json')).read_text())
    assert chosen==prior['selected_paths'] and torch.equal(sel,previous['selected'])
    calibration=prior['calibration'];raw=previous['calibration']
    neurons={int(k):v for k,v in calibration['neurons'].items()}
    before=digest(model);reader=Reader(model,neurons);receivers=[]
    checks=fixture();outputs={k:[] for k in ['native','delete','recycle','shifted_receiver','shifted_neurons']};stats={k:[] for k in outputs}
    loader=torch.utils.data.DataLoader(Images(chosen),batch_size=32,num_workers=4)
    for batch in loader:
        batch=batch.cuda();views=torch.cat((batch,batch.flip(-1)));n=len(batch)
        receiver=None
        for mode in outputs:
            f=reader(views,mode,receiver)
            if mode=='native':
                receiver=reader.receiver.clone();receivers.append(torch.stack((receiver[:n],receiver[n:]),1).cpu())
            outputs[mode].append(torch.stack((f[:n],f[n:]),1).cpu())
            stats[mode].append(torch.stack((reader.stats[:n],reader.stats[n:]),1))
        if 'native_forward_error' not in checks:
            error=float((reader(batch,'native')-normalize(model.encode_image(batch),dim=-1)).abs().max())
            checks['native_forward_error']=error;assert error<2e-6
    outputs={k:torch.cat(v) for k,v in outputs.items()};stats={k:torch.cat(v) for k,v in stats.items()}
    for name in ['native','delete']:
        checks[name+'_previous_feature_error']=float((outputs[name]-previous['features'][name]).abs().max())
        assert checks[name+'_previous_feature_error']<2e-6
    error=float((outputs['native']-cache[sel]).abs().max());after=digest(model)
    assert error<1e-5 and before==after and all(p.grad is None for p in model.parameters())
    torch.save(dict(features=outputs,selected=sel,labels=labels[sel],statistics=stats,calibration=raw,receivers=torch.cat(receivers)),O/(split+'-features.pt'))
    report=dict(selected_paths=chosen,calibration=calibration,checks=checks,native_feature_error=error,parameter_hash_before=before,parameter_hash_after=after,seconds=time.time()-start)
    (O/(split+'-features.json')).write_text(json.dumps(report,indent=2));print('DONE',split,report['checks'],flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
