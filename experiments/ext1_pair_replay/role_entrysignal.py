"""Per-sketch entry measurements only, without pixel edits or additional queries."""
from . import role_inputradius as entry, role_writebind as wb
from .radial import torch as t, io, np


@t.inference_mode()
def run():
    v = wb.setup().visual
    paths = io.paths()[0]
    mean,sd = [t.tensor(a,device='cuda')[:,None,None] for a in (io.CLIP_MEAN,io.CLIP_STD)]
    vals, checks = [], []
    for b in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        im = (b.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/sd
        z = v.conv1(im).flatten(2).transpose(1,2).double()+v.positional_embedding[1:].double()
        u,e = entry.decomp(z,v.ln_pre.eps)
        vals.append(u.cpu())
        checks.append(e)
    x = t.cat(vals)
    e = t.stack(checks).amax(0)
    assert x.shape==(14179,12) and x.isfinite().all() and e.max()<1.e-8
    print(x.mean(0),e,flush=True)
    np.savez_compressed(io.OUT/'role_entrysignal.npz', x=x.float().numpy(), e=e.cpu().numpy(),
                        code=io.sha(__file__), entry=io.sha(entry.__file__), wb=io.sha(wb.__file__),
                        ck=io.visual.CHECKPOINT_SHA, gpu=t.cuda.get_device_name(), sk=io.COVERAGE['sketch'])


if __name__ == '__main__':
    run()
