"""Replay only the 4096 authorized seen photos. Use every reference in the original order."""

import torch

from experiments.attention_specific_reflection import capture
from experiments.fixed_photo_reference import bank
from experiments.layernorm_fiber import common
from tf_sbir import attention_specific_reflection as method
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = common.data
FILE = capture.DEST / "anchors.pt"


def signature():
    return (capture.signature(), data.encode.sha(__file__), data.encode.sha(bank.__file__))


@torch.inference_mode()
def run():
    data.setup()
    memory, digest = common.capture.reference()
    all_rows = data.evaluate.read(capture.CACHE / "seen/rows.json")
    assert data.encode.rows_digest(all_rows) == bank.SEEN
    paths = [p for p in all_rows if p.split("/")[1] == "photo"]
    assert [bank.row_id(p) for p in paths] == memory["ids"] and len(paths) == 4096
    model = common.capture.reader()
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    batches = []
    for b in threaded_batches(data.encode.Pixels(capture.CACHE / "pixels", paths), 96, 2, True):
        x = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        _, w, v = capture.heads.read_heads(model, (x - mean) / sd)
        batches.append(method.nested(w, v, model.blocks[-1].attn.out_proj.weight))
    fields = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
    fields["m"] = fields.pop("full")
    replay = torch.nn.functional.normalize(fields["m"] @ model.visual.proj)
    error = float((replay - memory["patch"].cuda()).abs().max())
    assert error < 1e-4, error
    torch.save(dict(fields={k: x.cpu() for k, x in fields.items()}, signature=signature(), bank=digest), FILE)
    data.encode.write_json(FILE.with_suffix(".json"), dict(bank=digest, signature=signature(),
                           replay_error=error, rows=len(paths), order=data.encode.rows_digest(paths)))
    print("anchors", len(paths), error, flush=True)


if __name__ == "__main__":
    run()
