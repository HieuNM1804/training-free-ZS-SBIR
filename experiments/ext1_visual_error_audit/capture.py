"""Build the two existing Ext-1 descriptor sets separately. No candidate method."""

import hashlib
import json
from pathlib import Path
import re
import sys

import torch
from torch.nn import functional as F

from experiments.text_visual_fusion.encode import Pixels
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir import static_patch_read as fixed, text_visual_fusion as visual


ROOT = Path(__file__).resolve().parents[2]
CACHE = Path("/kaggle/working/text-query-visual-fusion/run")
ENCODED = Path("/kaggle/working/spatial-evidence-crossover/encoded")
META = ROOT/"audit"
OUT = ROOT/"results"
COVERAGE = {"sketch":"ca726b9f1c001f13af5c58035cf7b1ec996f15cae2b38f7007a4c892c5115576",
            "photo":"a8bfe6933994e7b704d35af7386959246d271f5cc21db81676f0bb7d93548c2a"}
ARCHIVE = {"photo":"92cd8616bcf6d4c6ecbfcd50488c2c5eec5ab13aaf395bd142c6dcb3d365921e",
           "sketch":"ac78aeaa3665bb03c4527826326d71c3f4ed5ad4bca3b8b465fd540e977dcd8a"}


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def setup():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    META.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)


def paths():
    rows = json.loads((CACHE/"sketchy_1/rows.json").read_bytes())
    grouped = []
    for k,h in COVERAGE.items():
        a = sorted(x for x in rows if x.split("/")[1]==k)
        names = ["/kaggle/working/clip-rank/sketchy/input/"+p.split("/",1)[1] for p in a]
        assert hashlib.sha256("\n".join(names).encode()).hexdigest()==h
        grouped.append(a)
    assert [len(x) for x in grouped]==[14179,17100]
    return grouped


def labels():
    q,g = paths()
    names = sorted({Path(p).parent.name for p in g})
    by_name = {(Path(p).parent.name,Path(p).stem):i for i,p in enumerate(g)}
    src = [by_name[Path(p).parent.name,re.sub(r"-[0-9]+$","",Path(p).stem)] for p in q]
    assert len(names)==25 and len(by_name)==len(g) and len(set(src))==2500
    return names,torch.tensor([names.index(Path(p).parent.name) for p in g]),torch.tensor(src)


@torch.inference_mode()
def clean(role):
    """Use exactly the original query, individual image normalization and all 49 patches."""
    filenames = paths()[0 if role=="sketch" else 1]
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = visual.VisualReadouts(ck)
    v = reader.visual
    bank = fixed.filters(reader)
    mu = torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd = torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    y,attn,edges = [],[],[]
    for j,b in enumerate(threaded_batches(Pixels(CACHE/"pixels",filenames),64,2,True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        # Diagnostic pixel energy is never used as an input to the encoder.
        gray = x.mean(1,keepdim=True)
        e = F.pad((gray[:,:,1:]-gray[:,:,:-1]).abs(),(0,0,0,1))+F.pad(
            (gray[:,:,:,1:]-gray[:,:,:,:-1]).abs(),(0,1,0,0))
        edges.append(F.avg_pool2d(e,32).flatten(1).cpu())
        z = v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z = v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
        for layer in reader.blocks[:-1]:
            z = layer(z)
        y.append(fixed.read(reader,z[1:],bank).cpu())
        t = reader.blocks[-1].ln_1(z[1:]).transpose(0,1)
        attn.append(F.linear(t,bank).transpose(1,2).softmax(-1).cpu())
        if j%96==0:
            print(role,j,flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in v.parameters())
    return dict(visual=torch.cat(y),attention=torch.cat(attn),edge=torch.cat(edges))


@torch.inference_mode()
def run(role):
    assert role in ("sketch","photo")
    setup()
    desc = clean(role)
    torch.testing.assert_close(desc["visual"].norm(dim=1),torch.ones(len(desc["visual"])),atol=1e-5,rtol=0)
    f = META/(role+".pt")
    torch.save(desc,f)
    print("ready",role,sha(f),flush=True)


def features(mode):
    data = []
    for role in ("sketch","photo"):
        if mode=="zero":
            f = META/(role+".pt")
        else:
            assert mode=="recorded"
            f = ENCODED/("sketchy_1-"+role+".pt")
            assert sha(f)==ARCHIVE[role]
        data.append(torch.load(f,weights_only=True,map_location="cpu",mmap=True)["visual"].cuda())
    return data


if __name__=="__main__":
    run(sys.argv[1])
