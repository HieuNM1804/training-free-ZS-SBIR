import torch
from torch.nn.functional import normalize
from dataset import Images

@torch.inference_mode()
def choose(model,paths,features):
    selected=torch.randperm(len(paths),generator=torch.Generator().manual_seed(137))[:128]
    chosen=[paths[i] for i in selected.tolist()]
    loader=torch.utils.data.DataLoader(Images(chosen),batch_size=16,num_workers=4)
    acts={};last={};hooks=[];scores=[];positions=[];encoded=[]
    for layer,block in enumerate(model.visual.transformer.resblocks):
        if layer<6:hooks.append(block.mlp.gelu.register_forward_hook(lambda m,a,o,i=layer:acts.update({i:o.detach()})))
    hooks.append(model.visual.transformer.resblocks[-1].register_forward_hook(lambda m,a,o:last.update(x=o.detach())))
    try:
        for images in loader:
            encoded.append(normalize(model.encode_image(images.cuda()),dim=-1).cpu())
            x=last['x'][1:].permute(1,0,2);c=x-x.mean(-1,keepdim=True)
            kurt=c.pow(4).mean(-1)/c.square().mean(-1).square().clamp_min(1e-30)-3
            ix=kurt.argmax(1)+1;row=torch.arange(len(images),device=ix.device)
            scores.append(torch.stack([acts[i][ix,row].abs() for i in range(6)],1).cpu())
            positions.append(ix.cpu())
    finally:
        for hook in hooks:hook.remove()
    scores=torch.cat(scores);mean=scores.mean(0);top=mean.flatten().topk(10).indices
    neurons={}
    for index in top.tolist():neurons.setdefault(index//3072,[]).append(index%3072)
    error=float((torch.cat(encoded)-features[selected]).abs().max());assert error<1e-5
    return neurons,dict(selected=selected,positions=torch.cat(positions),scores=scores,mean_scores=mean),dict(paths=chosen,native_feature_error=error,neurons=neurons)
