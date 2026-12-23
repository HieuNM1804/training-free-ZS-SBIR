"""Read complementary, nonoverlapping subsets of a photo's native ViT-B/32 patch tokens."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from geometry import p
from rival_image_cache import SHARED,WEIGHTS,configure,to_clip


def visible_encoding(visual,patch_tokens,positions):
    index=positions[:,:,None].expand(-1,-1,patch_tokens.size(-1))
    kept=patch_tokens.gather(1,index)
    prefix=(visual.class_embedding+visual.positional_embedding[0]).to(kept)
    first=prefix[None,None].expand(len(kept),1,-1)
    x=visual.ln_pre(torch.cat((first,kept),1))
    output=visual.transformer(x.permute(1,0,2)).permute(1,0,2)
    return visual.ln_post(output[:,0])@visual.proj


@torch.inference_mode()
def run(part):
    configure()
    model=torch.jit.load(str(WEIGHTS),map_location="cuda").eval()
    visual=model.visual
    source=np.load(SHARED/"photo-pixels.npy",mmap_mode="r")
    ids=np.arange(part,len(source),4)
    halves=[]
    masks=[]
    endpoint_check=None
    for i in range(0,len(ids),256):
        chosen=ids[i:i+256]
        input_batch=to_clip(torch.from_numpy(source[chosen]))
        native=visual.conv1(input_batch).flatten(2).transpose(1,2)
        tokens=native+visual.positional_embedding[None,1:].to(native)
        if tokens.size(1)!=49:
            raise ValueError("Expected ViT-B/32 at 224 pixels")
        if endpoint_check is None:
            all49=torch.arange(49,device="cuda")[None].expand(16,-1)
            ref=normalize(model.encode_image(input_batch[:16]).float(),dim=1)
            check=normalize(visible_encoding(visual,tokens[:16],all49).float(),dim=1)
            endpoint_check=float((ref*check).sum(1).min())
            if endpoint_check<.9999:
                raise ValueError("Full-token path did not recover the checkpoint")
        permutations=np.stack([np.random.default_rng(np.random.SeedSequence([42,int(j)])).permutation(49) for j in chosen])
        left=np.sort(permutations[:,:24],axis=1)
        right=np.sort(permutations[:,24:],axis=1)
        if not np.all(np.sort(np.concatenate((left,right),axis=1),axis=1)==np.arange(49)):
            raise ValueError("A token was observed twice or lost")
        readings=[]
        for keep in (left,right):
            feat=visible_encoding(visual,tokens,torch.from_numpy(keep).cuda())
            readings.append(normalize(feat.float(),dim=1).cpu())
        halves.append(torch.stack(readings,dim=1))
        masks.append(torch.from_numpy(left).to(torch.uint8))
    dest=p/f"lexical-views-{part}.pt"
    temp=dest.with_suffix(".tmp")
    torch.save({"ids":torch.from_numpy(ids),"features":torch.cat(halves),"left_indices":torch.cat(masks),
                "min_complete_cosine":endpoint_check,"seed":42,"code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},temp)
    temp.replace(dest)
    print(json.dumps({"photos":len(ids),"complete_cosine":endpoint_check}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",type=int,choices=range(4))
    run(parser.parse_args().part)
