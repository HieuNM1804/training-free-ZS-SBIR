"""Identify the immutable file via text-only reconstruction. No image is read here."""

import sys

import torch
from torch.nn import functional as F

from experiments.fixed_prefix_routing import study as base


@torch.inference_mode()
def run(commit):
    base.setup()
    loc = base.checkpoint()
    base.fusion.check_file(loc,base.fusion.CHECKPOINT_SHA)
    raw = base.native_clip.build_model(torch.jit.load(str(loc),map_location="cpu").state_dict())
    raw = raw.float().eval().requires_grad_(False).cuda()
    fn = base.ASSET/"raw-text-bank.pt"
    source = torch.load(fn,weights_only=True,map_location="cuda")
    ids = base.json.loads(base.TOK.read_bytes())["ids"]
    extra = base.TOK.with_name("forensic.json")
    alternate = base.json.loads(extra.read_bytes())
    assert alternate["rows"]==601
    def table(rows):
        x = torch.nn.utils.rnn.pad_sequence([torch.tensor(v) for v in rows],batch_first=True)
        x = F.pad(x,(0,77-x.shape[1])).cuda()
        return F.normalize(torch.cat([raw.encode_text(b) for b in x.split(128)]),dim=-1)
    m = dict(commit=commit,template=alternate["template"],hash=base.sha(fn),tokens=base.sha(base.TOK),
             comparison=base.sha(extra),checkpoint=base.fusion.CHECKPOINT_SHA,
             script=base.sha(__file_path()),results={})
    for i,key in enumerate(("source","target")):
        y = source[key].float()
        print(key,"norms",y.norm(dim=1).amin().item(),y.norm(dim=1).mean().item(),y.norm(dim=1).max().item())
        y = F.normalize(y,dim=1)
        a = table(ids[i])
        b = table(alternate["ids"][i])
        plain = table([v[:-2]+[49407] for v in ids[i]])
        ref = {"prescribed":a,"other_historical":b,"historical_foundation":F.normalize(a+b,dim=1),
               "drop_penultimate":plain}
        for j,k in enumerate(alternate["other"]):
            ref[k] = table(alternate["other"][k][i])
        result = m["results"][key] = {}
        for label,z in ref.items():
            dots = (z*y).sum(1)
            distances = (z-y).norm(dim=1)
            dst = y@z.T
            fields = dict(min_cos=dots.min().item(),mean_cos=dots.mean().item(),mean_l2=distances.mean().item(),
                   max_l2=distances.max().item(),count_near=int((distances<1e-4).sum()),
                   nearest_identity=int((dst.argmax(1)==torch.arange(len(z),device=z.device)).sum()))
            result[label] = fields
            print(key,label,fields,flush=True)
    base.write(base.OUT/"forensic.json",m)


def __file_path():
    return base.Path(__file__)


if __name__=="__main__":
    run(sys.argv[1])
