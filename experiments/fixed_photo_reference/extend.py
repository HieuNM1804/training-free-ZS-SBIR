"""Size control: all RGB photographs of the same vetted seen classes, no new categories."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from experiments.fixed_photo_reference import bank
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches
from tf_sbir.text_visual_fusion import VisualReadouts


STAGE=bank.ROOT/"extra-seen"


def prepare():
    refs=evaluate.read(bank.OLD/"seen/rows.json")
    assert encode.rows_digest(refs)==bank.SEEN
    classes=sorted({p.split("/")[2] for p in refs if p.split("/")[1]=="photo"})
    root=next(Path("/kaggle/input").glob("*/*/sketchy/Sketchy"))/"photo"
    originals=sorted([p for c in classes for p in (root/c).iterdir() if p.is_file()])
    small=evaluate.read(bank.DEST/"anchors.json"); already=set(small["ref_row_ids"])
    STAGE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        def take(p):
            b=p.read_bytes();h=hashlib.sha256(b).hexdigest()
            name="sketchy/photo/"+p.relative_to(root).as_posix()
            identity=bank.row_id(name)
            if identity not in already:
                dest=STAGE/identity
                if not dest.is_file():
                    tmp=STAGE/(identity+".tmp")
                    tmp.write_bytes(b);tmp.replace(dest)
            return identity,h,name
        physical=list(pool.map(take,originals))
    available=[row[0] for row in physical]
    assert len(available)==len(originals) and already.issubset(available)
    encode.write_json(bank.DEST/"larger-manifest.json",{"same_seen_classes":len(classes),
        "raw_files":len(originals),"rows":len(available),"rows_excluded":0,
        "duplicate_content_rows":len(physical)-len({row[1] for row in physical}),
        "additional":[i for i in available if i not in already],"ordered_paths_sha256":encode.rows_digest([r[2] for r in physical]),
        "content_sha256":[r[1] for r in physical],"ids":available,"small_bank":small["bank_sha256"],"source":encode.sha(__file__)})
    print("larger",len(available),len(originals),flush=True)


class Photos:
    def __init__(self,ids):self.ids=ids
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        with Image.open(STAGE/self.ids[i]) as im:
            return torch.from_numpy(np.array(im.convert("RGB").resize((224,224),Image.Resampling.BILINEAR)))


@torch.inference_mode()
def embed(rank):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ids=evaluate.read(bank.DEST/"larger-manifest.json")["additional"][rank::2]
    reader=VisualReadouts(next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt")))
    mu=torch.tensor(CLIP_MEAN,device="cuda").view(1,3,1,1)
    sd=torch.tensor(CLIP_STD,device="cuda").view(1,3,1,1)
    parts={"native":[],"patch":[]}
    for raw in threaded_batches(Photos(ids),96,2,True):
        x=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        values=reader((x-mu)/sd)
        for k in parts:parts[k].append(values[k].cpu())
    torch.save({"ids":ids,**{k:torch.cat(xs) for k,xs in parts.items()}},bank.DEST/f"extra-{rank}.pt")
    print(rank,len(ids),flush=True)


def merge():
    files=["anchors.pt","extra-0.pt","extra-1.pt"]
    parts=[torch.load(bank.DEST/f,mmap=True,weights_only=True) for f in files]
    ids=[n for pack in parts for n in pack["ids"]]
    man=evaluate.read(bank.DEST/"larger-manifest.json")
    position={identity:i for i,identity in enumerate(ids)}
    order=[position[identity] for identity in man["ids"]]
    ids=[ids[i] for i in order]
    assert len(ids)==man["raw_files"]==len(position) and ids==man["ids"]
    result={k:torch.cat([p[k] for p in parts])[order] for k in ("native","patch")}
    assert all(torch.isfinite(x).all() and (x.norm(dim=1)-1).abs().max()<1e-5 for x in result.values())
    dst=bank.DEST/"larger-anchors.pt";torch.save({"ids":ids,**result},dst)
    encode.write_json(bank.DEST/"larger-anchors.json",{"rows":len(ids),"rows_excluded":0,"bank_sha256":encode.sha(dst),
          "id_hash":encode.rows_digest(ids),"manifest":encode.sha(bank.DEST/"larger-manifest.json"),"files":files})
    print("verified",len(ids),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--worker",type=int);p.add_argument("--merge",action="store_true")
    a=p.parse_args()
    if a.merge:merge()
    elif a.worker is not None:embed(a.worker)
    else:prepare()
