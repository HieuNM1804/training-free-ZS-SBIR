import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

@torch.inference_mode()
def extract(model,cache,selected):
    from image_data import Images
    state={};records=[];selected_set=set(selected.tolist());retained=[]
    def capture(module,args):state['x']=args[0].detach().clone()
    handle=model.visual.transformer.resblocks[-1].register_forward_pre_hook(capture)
    try:
        for batch,pixels in enumerate(DataLoader(Images(cache['paths']),batch_size=32,num_workers=2,shuffle=False)):
            start=batch*32;native=normalize(model.encode_image(pixels.cuda()),dim=-1)
            assert torch.equal(native.cpu(),cache['native'][start:start+len(pixels)])
            take=[i for i in range(len(pixels)) if start+i in selected_set]
            if take:
                records.append(state['x'][:,take].cpu());retained.extend(start+i for i in take)
    finally:handle.remove()
    assert retained==selected.tolist()
    return torch.cat(records,1)

@torch.inference_mode()
def transfer(visual,recipient,donor):
    block=visual.transformer.resblocks[-1]
    original=block.ln_1(recipient)
    values=block.ln_1(torch.cat([recipient[:1],donor[1:]],0))
    message=block.attn(original[:1],original,values,need_weights=False)[0][0]
    cls=recipient[0]+message;cls=cls+block.mlp(block.ln_2(cls))
    return normalize(visual.ln_post(cls)@visual.proj,dim=-1)
