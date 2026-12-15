"""One-shot stroke support projection on sketches only."""
import sys
import torch
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import score, freeze, support_limit as model


def apply(v, a, g, op, base):
    weights, diag = model.limited(a,g)
    return freeze.pool(v,weights,op), diag


@torch.inference_mode()
def main(commit):
    from experiments.ext1_visual_error_audit.mvp.check_projection import verify
    verify()
    io.setup()
    run, diag, log = score.encode("sketch", apply)
    print("M E projected active moved", diag.mean(0), flush=True)
    score.run("coverage", commit, [__file__, model.__file__], run, {"support": diag}, [log])


if __name__ == "__main__":
    main(sys.argv[1])
