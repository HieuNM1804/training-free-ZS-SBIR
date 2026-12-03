"""Original-image extraction, kept separate from diagnostic labels and scoring."""
import hashlib,torch
from torch.utils.data import DataLoader
from image_data import Images

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def encode(reader,paths,reference,role):
    rows={};checks=dict(native_cache=0.,manual_replay=0.,batch_order=0.,singleton=0.)
    for i,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        pixels=pixels.cuda();data,error=reader.extract(pixels)
        checks['manual_replay']=max(checks['manual_replay'],error)
        mismatch=float((data['native'].cpu()-reference[32*i:32*(i+1)]).abs().max())
        checks['native_cache']=max(checks['native_cache'],mismatch);assert mismatch<1e-5
        if role=='sketch':assert mismatch==0.
        if i==0:
            rev,_=reader.extract(pixels.flip(0));one,_=reader.extract(pixels[:1])
            for name in ['native','query']:
                a=data[name].double().flatten(1);b=rev[name].flip(0).double().flatten(1);c=one[name].double().flatten(1)
                checks['batch_order']=max(checks['batch_order'],float(((a-b).norm(dim=-1)/a.norm(dim=-1).clamp_min(1e-12)).max()))
                checks['singleton']=max(checks['singleton'],float(((a[:1]-c).norm(dim=-1)/a[:1].norm(dim=-1).clamp_min(1e-12)).max()))
            assert checks['batch_order']<1e-5 and checks['singleton']<1e-5,checks
        for name,value in data.items():
            if role=='sketch' or name in ['native','query']:rows.setdefault(name,[]).append(value.cpu())
        if i%16==0:print('ENCODE',role,i*32,len(paths),flush=True)
    return {k:torch.cat(v) for k,v in rows.items()},checks
