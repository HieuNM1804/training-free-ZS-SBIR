"""Build the already specified photo and sketch covariance from the same original ViT patch values."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.depiction_cross_moments import capture, gaussian
from experiments.lexical_rank_calibration import common as data, head_interchange as heads
from tf_sbir import depiction_cross_moments as moment
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.text_visual_fusion import VisualReadouts


OUT = data.ROOT / "transfer-covariances"
FIELDS = tuple("mean_" + k for k in ("uu", "vv", "cross", "shuffled"))


def sources():
    return {**gaussian.sources(), **data.sources(Path(__file__), Path(heads.__file__))}


def original_parts(reader, img):
    carrier, attention, value = heads.read_heads(reader, img)
    across_heads = (attention[:, :, :, None] * value).transpose(1, 2).flatten(2)
    messages = F.linear(across_heads, reader.blocks[-1].attn.out_proj.weight)
    native = heads.block.head(reader, carrier, messages.sum(1))
    parts = messages @ reader.visual.proj
    return native, parts / parts.sum(1).norm(dim=1)[:, None, None]


@torch.inference_mode()
def build(split, worker, lock=None, verify=False):
    data.setup()
    if split == "tuberlin":
        assert lock and data.encode.sha(data.OUT / "decision.json") == lock
        decision = data.evaluate.read(data.OUT / "decision.json")
        assert decision["transfer_eligible"] and decision["sources"].items() >= sources().items()
    elif not verify:
        raise ValueError("Sketchy is used only to check the equivalent extraction.")
    mem = torch.load(data.base.REF / "anchors.pt", weights_only=True, mmap=True)
    meta = data.evaluate.read(data.base.REF / "anchors.json")
    assert data.encode.sha(data.base.REF/"anchors.pt") == meta["bank_sha256"] and len(mem["native"]) == 4096
    nu,nv=moment.axes(mem["native"]),moment.axes(mem["patch"])
    ck=next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader=VisualReadouts(ck)
    paths=set(data.evaluate.read(data.base.CACHE/split/"rows.json"))
    through=data.evaluate.read(data.base.CACHE/split/"ready.json")["through_chunk"]
    batches=[]
    for n in range(worker,through,2):
        names=data.evaluate.read(data.base.CACHE/f"chunk-{n:04}.json")
        ids=[i for i,p in enumerate(names) if p in paths]
        if ids:batches.append((n,names,ids))
    if verify:
        batches=[batches[j] for j in sorted({0,len(batches)//2,len(batches)-1})]
    d=OUT/split;d.mkdir(parents=True,exist_ok=True)
    sig=sources()
    worst,delta,count=0.,0.,0
    mu=torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd=torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    for n,names,ids in batches:
        if verify:ids=ids[:24]
        dest=d/f"{n:04}.pt"
        signature=(data.encode.rows_digest([names[k] for k in ids]),sig,meta["bank_sha256"])
        if not verify and dest.is_file():
            pack=torch.load(dest,mmap=True,weights_only=True)
            assert pack["signature"] == signature and pack["ids"] == ids
            count+=len(ids);continue
        base=torch.load(data.base.CACHE/f"features/{n:04}.pt",mmap=True,weights_only=True)["fields"]
        exact=torch.load(data.EXACT/f"{n:04}.pt",mmap=True,weights_only=True)
        assert tuple(exact["signature"])==(data.encode.rows_digest(names),data.capture.signature())
        fields=exact["fields"]
        rows=data.encode.Pixels(data.base.CACHE/"pixels",[names[k] for k in ids])
        output={k:[] for k in FIELDS};done=0
        for raw in threaded_batches(rows,48,2,True):
            x=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
            u,parts=original_parts(reader,(x-mu)/sd)
            used=ids[done:done+len(x)]
            un,v=base["native"][used].cuda(),base["patch"][used].cuda()
            worst=max(worst,float((u-un).abs().max()),float((parts.sum(1)-v).abs().max()))
            assert worst<3e-5,worst
            c=moment.describe(un,v,parts,fields["directions"][used].cuda().float(),fields["mass"][used].cuda(),
                              fields["variation"][used].cuda(),nu,nv)
            for k in FIELDS:output[k].append(c[k][:,:16,:16].half().cpu())
            done+=len(used)
        assert done==len(ids)
        output={k:torch.cat(v) for k,v in output.items()}
        if verify:
            prev=torch.load(capture.DEST/f"{n:04}.pt",weights_only=True,mmap=True)
            index={pos:j for j,pos in enumerate(prev["positions"])}
            take=[index[pos] for pos in ids]
            before=gaussian.codes({k:prev["fields"][k][take] for k in FIELDS},"mean",False)["joint"]
            after=gaussian.codes(output,"mean",False)["joint"]
            for x,y in zip(before,after,strict=True):
                delta=max(delta,float((x-y).norm()/x.norm().clamp_min(1e-12)))
            assert delta<.001,delta
        else:
            tmp=dest.with_suffix(".partial")
            torch.save({"fields":output,"ids":ids,"signature":signature},tmp);tmp.replace(dest)
        count+=len(ids)
        if n%12<2:print(split,worker,n,count,flush=True)
    data.encode.write_json(data.OUT/f"{'equivalence' if verify else 'capture'}-{split}-{worker}.json",
             {"split":split,"worker":worker,"rows":count,"readout_max_abs_error":worst,"covariance_relative_error":delta,
              "bank":meta["bank_sha256"],"sources":sig,"decision":lock})
    print(split,count,worst,delta,flush=True)


def load_archive(paths, split, bank):
    pos={p:i for i,p in enumerate(paths)}
    assert len(pos)==len(paths)
    seen=set();output=None
    for file in sorted((OUT/split).glob("*.pt")):
        n=int(file.stem);names=data.evaluate.read(data.base.CACHE/f"chunk-{n:04}.json")
        p=torch.load(file,mmap=True,weights_only=True)
        rows=[names[j] for j in p["ids"]]
        assert p["signature"]==(data.encode.rows_digest(rows),sources(),bank)
        ids=[pos[row] for row in rows]
        assert seen.isdisjoint(ids);seen.update(ids)
        z=gaussian.codes(p["fields"],"mean",False)["joint"]
        if output is None:
            output=[torch.empty((len(paths),v.shape[1]),device="cuda") for v in z]
        for a,b in zip(output,z,strict=True):a[ids]=b.cuda()
    assert len(seen)==len(paths)
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",choices=(*data.SPLITS,"tuberlin"),required=True)
    parser.add_argument("--worker",choices=(0,1),type=int,required=True)
    parser.add_argument("--verify",action="store_true");parser.add_argument("--lock")
    args=parser.parse_args()
    build(args.split,args.worker,args.lock,args.verify)
