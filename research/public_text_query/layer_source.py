"""Read frozen visual CLS states through the unchanged CLIP output projection."""
import sys,json,time
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
from text_encoder import P
sys.path.insert(0,str(P/'register-mechanism-audit'))
from dataset import Images

@torch.inference_mode()
def extract_layers(model, paths, reference, output, split):
    state={};handles=[];features={i:[] for i in [8,10,11,12]}
    visual=model.visual
    for layer in features:
        def capture(module,args,result,layer=layer):
            state[layer]=normalize(visual.ln_post(result[0])@visual.proj,dim=1)
        handles.append(visual.transformer.resblocks[layer-1].register_forward_hook(capture))
    start=time.time();native_error=0.
    try:
        loader=DataLoader(Images(paths),batch_size=128,num_workers=2,pin_memory=True,shuffle=False)
        for step,pixels in enumerate(loader):
            z=normalize(model.encode_image(pixels.cuda(non_blocking=True)).float(),dim=1)
            assert torch.equal(z,state[12])
            for layer in features:features[layer].append(state[layer].cpu())
            lo=step*128
            native_error=max(native_error,float((z.cpu()-reference[lo:lo+len(z)]).abs().max()))
            if step%20==0:
                progress={'split':split,'stage':'encoding','batch':step,'batches':len(loader),'seconds':time.time()-start,'native_max_error':native_error}
                print(progress,flush=True);(output/(split+'-encoding.json')).write_text(json.dumps(progress))
    finally:
        for handle in handles:handle.remove()
    assert native_error<2e-4
    features={k:torch.cat(v) for k,v in features.items()}
    assert all(len(v)==len(paths) for v in features.values())
    torch.save(features,output/(split+'-features.pt'))
    return features,{'native_feature_max_error':native_error,'encoding_seconds':time.time()-start,'images':len(paths),'augmentations':False}
