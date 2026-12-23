"""One-way photo ingestion, then one RGB in and one score table out."""
from pathlib import Path
import ctypes as ct
import errno, json, os, struct, sys, time
import torch as t
import tabulate
import numpy as np
import cv2
from torch.nn.functional import normalize
from experiments.ext1_pair_replay.role_zsingle import text_bank
from baselines.text601_k8_sum.native_clip import build_model
from tf_sbir.data import CLIP_MEAN, CLIP_STD
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA, check_file

PIXELS = 224 * 224 * 3
MODES = ['CLIP','Z','shift','mirror','scatter','border','mix_shift','mix_mirror','mix_scatter','mix_border']

def variants(rgb):
    x=rgb[0].numpy()
    ink=255-cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    kernel=np.ones((3,3),np.uint8)
    dil=cv2.dilate(ink,kernel)
    close=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,kernel)
    inc=(close-ink).ravel()
    values=inc[inc>0]
    rng=np.random.default_rng(42)
    def move(border):
        white=((ink==0)&(close==0)).ravel()
        eligible=white&(dil.ravel()>0) if border else white
        ids=rng.permutation(np.flatnonzero(eligible))
        if len(ids)<len(values): ids=np.concatenate([ids,rng.permutation(np.flatnonzero(white&~eligible))])
        out=ink.copy()
        if len(ids)<len(values): raise ValueError('insufficient border control sites')
        out.ravel()[ids[:len(values)]]=values
        assert (out-ink).sum()==inc.sum()
        return out
    shifted=t.full_like(rgb,255)
    shifted[:,:,2:,:]=rgb[:,:,:-2,:]
    yield shifted
    yield rgb.flip(2)
    for v in [move(False),move(True)]:
        yield t.from_numpy(np.repeat((255-v)[None,:,:,None],3,axis=3))
def restrict():
    # Only the worker itself. All model, CUDA and Python resources are warm.
    lib = ct.CDLL('libseccomp.so.2')
    lib.seccomp_init.restype = ct.c_void_p
    ctx = ct.c_void_p(lib.seccomp_init(0x7fff0000))
    if not ctx: raise RuntimeError('seccomp_init')
    names = 'open openat openat2 creat socket connect execve execveat ptrace process_vm_readv pidfd_getfd io_uring_setup'.split()
    for name in names:
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number < 0 or lib.seccomp_rule_add(ctx, 0x50000 | errno.EACCES, number, 0):
            raise RuntimeError(name)
    if lib.seccomp_attr_set(ctx, 4, 1): raise RuntimeError('thread sync')
    if lib.seccomp_load(ctx): raise RuntimeError('seccomp_load')
    lib.seccomp_release(ctx)
    for path in ['/kaggle/input', '/proc/self/environ', '/kaggle/working', __file__]:
        try: os.open(path, os.O_RDONLY)
        except PermissionError: continue
        raise RuntimeError('read access after freeze')
    return names


def receive(n):
    raw = sys.stdin.buffer.read(n)
    if len(raw) != n: raise EOFError('short frame')
    return t.frombuffer(bytearray(raw), dtype=t.uint8).view(-1,224,224,3)


class Index:
    def __init__(self, model, banks, count):
        self.visual = model.visual
        self.mean, self.std = [banks.new_tensor(x)[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
        self.qbank = banks[0]
        self.features = t.cat([self.encode(receive(PIXELS*min(64,count-i))) for i in range(0,count,64)])
        logits = 100*(self.features @ banks[1].T)
        self.probs = logits.softmax(1)
    def encode(self,x):
        rgb = x.cuda().permute(0,3,1,2).contiguous().float()/255
        return normalize(self.visual((rgb-self.mean)/self.std).float(),dim=1)

    def scores(self, x):
        if x.shape != (1,224,224,3): raise ValueError('exactly one sketch')
        q = self.encode(x)[0]
        words = (100*(self.qbank @ q)).softmax(0)
        z = self.probs @ words
        changes=[]
        for alt in variants(x):
            v=self.encode(alt)[0]
            changes.append(self.probs @ (100*(self.qbank @ v)).softmax(0))
        return t.stack([self.features @ q,z,*changes,*[(v+z)/2 for v in changes]]).cpu().contiguous()

@t.inference_mode()
def main():
    start=time.monotonic()
    t.manual_seed(42); t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
    check_file(ck, CHECKPOINT_SHA)
    model=build_model(t.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    assert not any(p.requires_grad for p in model.parameters())
    n,=struct.unpack('<I',sys.stdin.buffer.read(4))
    index=Index(model,text_bank(model),n)
    dummy=t.ones((1,224,224,3),dtype=t.uint8)
    index.scores(dummy).numpy().tobytes()
    meta=dict(modes=MODES,photos=n,checkpoint=CHECKPOINT_SHA,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    meta['denied']=restrict()
    print(json.dumps(meta),flush=True)
    while header:=sys.stdin.buffer.read(4):
        size,=struct.unpack('<I',header)
        if size!=PIXELS:
            sys.stdin.buffer.read(size)
            print('REJECT',flush=True)
            continue
        sys.stdout.buffer.write(index.scores(receive(size)).numpy().tobytes())
        sys.stdout.buffer.flush()

if __name__=='__main__': main()
