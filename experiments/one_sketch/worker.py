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
MODES=['CLIP','Z','query','sym','mean_logits','shared','residual','perm','shrink','entropy']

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
        self.qbank,self.pbank = banks
        self.perm=t.randperm(len(self.qbank),device=banks.device)
        direct, reflected=[],[]
        for i in range(0,count,64):
            pix=receive(PIXELS*min(64,count-i))
            direct.append(self.encode(pix))
            reflected.append(self.encode(pix.flip(2)))
        self.features=t.cat(direct)
        self.probs=(100*(self.features @ banks[1].T)).softmax(1)
        self.flip=(100*(t.cat(reflected) @ banks[1].T)).softmax(1)

    def encode(self,x):
        rgb = x.cuda().permute(0,3,1,2).contiguous().float()/255
        return normalize(self.visual((rgb-self.mean)/self.std).float(),dim=1)

    def scores(self, x):
        if x.shape != (1,224,224,3): raise ValueError('exactly one sketch')
        q = self.encode(x)[0]
        r=self.encode(x.flip(2))[0]
        direct=100*(self.qbank@q); mirror=100*(self.qbank@r)
        m=(direct+mirror)*.5
        u=(direct-mirror)*.5; u=u-u.mean()
        v=50*(self.pbank@(q-r)); v=v-v.mean()
        def common(w):
            return u.sign()*t.minimum(u.abs(),(u.sign()*w).relu())
        h=common(v)
        def avg(delta):return ((m+delta).softmax(0)+(m-delta).softmax(0))*.5
        a,b=direct.softmax(0),mirror.softmax(0)
        confident=lambda w:t.special.entr(w).sum()
        Q=t.stack([(a+b)/2,m.softmax(0),avg(h),avg(u-h),avg(common(v[self.perm])),
                   avg(u*(h.norm()/u.norm().clamp_min(1e-8))),t.where(confident(a)<confident(b),a,b)])
        scores=((self.probs@Q.T)+(self.flip@Q.T))*.5
        return t.cat((t.stack([self.features@q,self.probs@a,(self.probs@a+self.probs@b)/2]),scores.T)).cpu().contiguous()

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
