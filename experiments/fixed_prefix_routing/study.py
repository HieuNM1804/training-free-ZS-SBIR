"""Is the name-dependent change between two templates carried by weights or values?"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from baselines.text601_k8_sum import native_clip
from tf_sbir import fixed_prefix_routing as model, text_visual_fusion as fusion
from experiments.fixed_prefix_routing import tokenize_bank

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT/"baselines/text601_k8_sum"
TOK = Path(__file__).with_name("tokens.json")
OUT = ROOT/"results"
CACHE = ROOT/"encoded"
PLAN = ("The two authorized prompts share all token IDs starting at index 5. Factor the "
        "outgoing prefix edges in every block into prefix vs suffix mass, allocation "
        "within the prefix, and prefix values. Advance the whole suffix causally for "
        "each of the eight hybrids. H1: values contribute more than half the projection "
        "on the mean template change. H2: together both key channels explain more than "
        "half the projection on the centered, noun-dependent template change. "
        "H3: of the key channels the mass term contributes more to the centered change "
        "than within-prefix allocation. Final layer only for decisions. Trace all "
        "depths using the fixed final lens. Compare with both original CLIP endpoints "
        "and the immutable bank. No images, additional text prompts or training.")


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def checkpoint():
    return next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))


def setup():
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)


def write(path,meta):
    path.write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")


@torch.inference_mode()
def run(commit):
    setup()
    checkpoint_path = checkpoint()
    info = json.loads((ASSET/"construction.json").read_bytes())
    tokens = json.loads(TOK.read_bytes())
    fusion.check_file(checkpoint_path,fusion.CHECKPOINT_SHA)
    assert info["checkpoint"]==fusion.FULL_MODEL_SHA
    assert tokens["words"]==info["vocabulary_sha256"]==sha(ASSET/"words.json")
    assert sha(ASSET/"raw-text-bank.pt")=="c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e"
    ids = [torch.tensor(z) for r in tokens["ids"] for z in r]
    ids = torch.nn.utils.rnn.pad_sequence(ids,batch_first=True).reshape(2,601,-1).cuda()
    jit = torch.jit.load(str(checkpoint_path),map_location="cpu")
    raw = native_clip.build_model(jit.state_dict()).float().eval().requires_grad_(False)
    digest = hashlib.sha256()
    for param in raw.parameters():
        digest.update(param.detach().numpy().tobytes())
    assert digest.hexdigest()==fusion.FULL_MODEL_SHA
    raw.cuda()
    state = {k:v for k,v in raw.state_dict().items() if not k.startswith("visual.")}
    padded = F.pad(ids.flatten(0,1),(0,77-ids.shape[-1]))
    canonical = F.normalize(torch.cat([raw.encode_text(b) for b in padded.split(128)]),dim=-1).view(2,601,-1)
    print("tokens",ids.shape,"keys",len(state),flush=True)
    bank = torch.load(ASSET/"raw-text-bank.pt",weights_only=True,map_location="cuda")
    reference = torch.stack([F.normalize(bank[t].float(),dim=1) for t in ("source","target")])
    # The archived file is a different pair of single prompts. Prove its identity independently.
    audit = TOK.with_name("forensic.json")
    doc = json.loads(audit.read_bytes())
    saved = [torch.tensor(z) for rows in doc["other"]["indefinite"] for z in rows]
    saved = torch.nn.utils.rnn.pad_sequence(saved,batch_first=True).cuda()
    padded_old = F.pad(saved,(0,77-saved.shape[-1]))
    rebuilt = F.normalize(torch.cat([raw.encode_text(b) for b in padded_old.split(128)]),dim=-1).view(2,601,-1)
    archive = (reference-rebuilt).norm(dim=-1)
    assert archive.max()<1e-5
    parts,direct,mass,errors = model.factor(state,ids)
    replay = (parts[-1,[0,7]]-direct).norm(dim=-1)
    base = (direct-canonical).norm(dim=-1)
    print("vs native",base.max().item(),flush=True)
    assert base.max()<1e-4
    pair = (parts[-1,[0,7]]*reference).sum(-1)
    print("max error",errors.tolist(),"endpoint",replay.max().item(),"archive",pair.amin(1).tolist(),
          pair.mean(1).tolist(),flush=True)
    assert replay.max()<1e-4 and (pair<.9999).all() and torch.isfinite(parts).all()
    terms = torch.stack([model.decompose(v) for v in parts])
    means = terms.mean(3)
    shares = means[:,:,:,1]/means[:,:,:1,0].clamp_min(1e-24)
    print("final",means[-1].tolist(),flush=True)
    for i,y in enumerate(shares):
        print(i+1,y[:,1:].cpu().numpy().round(5).tolist(),flush=True)
    assert not parts.requires_grad and not any(t.requires_grad or t.grad is not None for t in raw.parameters())
    cache = CACHE/"text.pt"
    torch.save(dict(corners=parts[-1].contiguous().clone(),direct=direct,canonical=canonical),cache)
    f = OUT/"text.npz"
    np.savez_compressed(f,power=terms.cpu().numpy(),mass=mass.cpu().numpy(),errors=errors.cpu().numpy(),
                        archive=archive.cpu().numpy(),canonical=base.cpu().numpy(),replay=replay.cpu().numpy(),reference=pair.cpu().numpy(),end=ids[0].argmax(1).cpu().numpy())
    files = [audit,Path(__file__),Path(model.__file__),Path(fusion.__file__),Path(native_clip.__file__),Path(tokenize_bank.__file__),TOK,ASSET/"words.json",
             ASSET/"raw-text-bank.pt",ASSET/"construction.json"]
    meta = dict(commit=commit,branch="research/fixed-prefix-routing",plan=PLAN,device=torch.cuda.get_device_name(),
                seed=42,checkpoint_file=fusion.CHECKPOINT_SHA,checkpoint=info["checkpoint"],factors=model.FACTORS,corners=model.CORNERS,
                sources={str(p.relative_to(ROOT)):sha(p) for p in files},sha256=sha(f),cache=sha(cache),
                components=["total","mean","centered"],statistics=["squared norm","dot with total"],
                shares=shares[-1].tolist())
    write(f.with_suffix(".json"),meta)
    print("ready",f.stat().st_size,flush=True)


if __name__=="__main__":
    run(sys.argv[1])
