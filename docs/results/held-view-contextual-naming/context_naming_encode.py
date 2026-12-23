"""Prepare the two-noun CLIP text bank and spatially complementary sketch measurements."""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers.models import BPE
from torch.nn.functional import normalize

from gain_budget import sha
from geometry import p
from lexical_views import visible_encoding
from rival_image_cache import SHARED, WEIGHTS, configure, to_clip


def tokenizer():
    vocab = json.loads((p/"vocab.json").read_bytes())
    merges = [tuple(s.split()) for s in (p/"merges.txt").read_text().splitlines()[1:] if s]
    bpe = BPE(vocab,merges,end_of_word_suffix="</w>")
    def tokens(text):
        if not text.isascii():
            raise ValueError("Unexpected non-ASCII public label")
        words = re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",text.lower())
        return [piece.id for word in words for piece in bpe.tokenize(word)]
    return tokens


def pack(rows):
    array = np.zeros((len(rows),77),dtype=np.int64)
    for i,row in enumerate(rows):
        seq = [49406,*row,49407]
        if len(seq)>77:
            raise ValueError("A prompt exceeds the CLIP context length")
        array[i,:len(seq)] = seq
    return torch.from_numpy(array).cuda()


@torch.inference_mode()
def text_bank(part):
    configure()
    start = time.perf_counter()
    model = torch.jit.load(str(WEIGHTS),map_location="cuda").eval()
    words = json.loads((p/"words.json").read_bytes())
    tokenize = tokenizer()
    # Punctuation after a closing parenthesis is one CLIP regex token, e.g. ").".
    single = [tokenize(f"a drawing of a {w}.") for w in words]
    first = [tokenize(f"a drawing of a {w} and a") for w in words]
    last = [tokenize(f"{w}.") for w in words]
    actual = torch.cat([normalize(model.encode_text(pack(single[i:i+256])).float(),dim=-1) for i in range(0,len(words),256)])
    cached = torch.load(p/"drawing.pt",weights_only=True).cuda()
    anchor_cosine = float((actual*cached).sum(1).min())
    if anchor_cosine<.99995:
        raise ValueError(f"Public single-prompt bank mismatch: {anchor_cosine}")
    ids = np.arange(part,len(words),4)
    dest = p/f"ctx-text-{part}.npy"
    out = np.lib.format.open_memmap(dest.with_suffix(".tmp"),mode="w+",dtype=np.float16,shape=(len(ids),len(words),512))
    flat = out.reshape(-1,512)
    count = len(ids)*len(words)
    for offset in range(0,count,512):
        indices = np.arange(offset,min(offset+512,count))
        prompts = [first[ids[k//len(words)]]+last[k%len(words)] for k in indices]
        feat = normalize(model.encode_text(pack(prompts)).float(),dim=-1)
        flat[offset:offset+len(indices)] = feat.half().cpu().numpy()
        if offset%16384==0:
            print(json.dumps({"text_rows":offset,"total":count}),flush=True)
    out.flush()
    del flat,out
    dest.with_suffix(".tmp").replace(dest)
    info = {"part":part,"words":len(words),"ids":ids.tolist(),"rows":count,"min_single_cosine":anchor_cosine,
            "weights_sha":sha(WEIGHTS),"words_sha":sha(p/"words.json"),"code_sha":sha(Path(__file__)),
            "sha256":sha(dest),"elapsed":time.perf_counter()-start}
    (p/f"ctx-text-{part}.json").write_text(json.dumps(info))
    print(json.dumps(info),flush=True)


@torch.inference_mode()
def sketch_views(part):
    configure()
    start = time.perf_counter()
    model = torch.jit.load(str(WEIGHTS),map_location="cuda").eval()
    visual = model.visual
    pixels = np.load(SHARED/"sketch-pixels.npy",mmap_mode="r")
    ids = np.arange(part,len(pixels),4)
    parts = []
    check = []
    for offset in range(0,len(ids),192):
        chosen = ids[offset:offset+192]
        original = to_clip(torch.from_numpy(pixels[chosen]))
        perm = np.stack([np.random.default_rng(np.random.SeedSequence([42,int(i)])).permutation(49) for i in chosen])
        readings = []
        for mirror,view in enumerate((original,original.flip(-1))):
            tokens = visual.conv1(view).flatten(2).transpose(1,2)
            tokens = tokens+visual.positional_embedding[None,1:].to(tokens)
            pos = perm if mirror==0 else (perm//7)*7+6-perm%7
            if tokens.size(1)!=49 or not np.all(np.sort(pos,axis=1)==np.arange(49)):
                raise ValueError("Wrong patch geometry")
            if offset==0:
                all49 = torch.arange(49,device="cuda")[None].expand(16,-1)
                ref = normalize(model.encode_image(view[:16]).float(),dim=1)
                test = normalize(visible_encoding(visual,tokens[:16],all49).float(),dim=1)
                check.append(float((ref*test).sum(1).min()))
            halves = []
            for s in (pos[:,:24],pos[:,24:]):
                encoded = visible_encoding(visual,tokens,torch.from_numpy(np.sort(s,axis=1)).cuda())
                halves.append(normalize(encoded.float(),dim=1).half().cpu())
            readings.append(torch.stack(halves,dim=1))
        parts.append(torch.stack(readings,dim=1))
    if min(check)<.9999:
        raise ValueError("The full patch path fails native CLIP validation")
    dest = p/f"ctx-views-{part}.pt"
    torch.save({"ids":torch.from_numpy(ids),"features":torch.cat(parts),"min_cosine":min(check),
                "code_sha":sha(Path(__file__)),"seed":42},dest.with_suffix(".tmp"))
    dest.with_suffix(".tmp").replace(dest)
    print(json.dumps({"sketches":len(ids),"sha":sha(dest),"min_cosine":min(check),"elapsed":time.perf_counter()-start}),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=("text","sketch"))
    cli.add_argument("part",type=int,choices=range(4))
    args = cli.parse_args()
    if args.stage=="text":
        text_bank(args.part)
    else:
        sketch_views(args.part)
