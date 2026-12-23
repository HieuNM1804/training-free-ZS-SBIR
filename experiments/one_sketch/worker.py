"""One-way photo ingestion, then one RGB in and one score table out."""
from pathlib import Path
import ctypes as ct
import errno, json, os, struct, sys, time
import torch as t
from torch.nn.functional import normalize
from experiments.ext1_pair_replay.role_zsingle import text_bank
from baselines.text601_k8_sum.native_clip import build_model
from tf_sbir.data import CLIP_MEAN, CLIP_STD
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA, check_file

PIXELS = 224 * 224 * 3
MODES = ['CLIP', 'Z', 'max_norm', 'photo_soft', 'outside_cap', 'inside_cap', 'random_cap']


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
        self.soft = (logits/2).softmax(1)
        self.peak = self.probs.amax(dim=1)
        self.head, self.ids = self.probs.topk(2, dim=1)
        self.perm = t.randperm(len(self.features),device=banks.device)

    def encode(self,x):
        rgb = x.cuda().permute(0,3,1,2).contiguous().float()/255
        return normalize(self.visual((rgb-self.mean)/self.std).float(),dim=1)

    def scores(self, x):
        if x.shape != (1,224,224,3): raise ValueError('exactly one sketch')
        q = self.encode(x)[0]
        words = (100*(self.qbank @ q)).softmax(0)
        z = self.probs @ words
        # Replace just the highest photo logit by its runner-up, including
        # the analytic correction to the softmax normalizer.
        idx = self.ids[:,0]
        gap = self.head[:,0]-self.head[:,1]
        capped = (z-gap*words[idx]).clamp_min(0)/(1-gap).clamp_min(1e-7)
        top = words.topk(32).indices
        support = t.zeros_like(words,dtype=t.bool).index_fill_(0,top,True)
        return t.stack((self.features @ q, z, z/self.peak, self.soft @ words,
                        t.where(support[idx],z,capped),t.where(support[idx],capped,z),
                        t.where(support[idx[self.perm]],z,capped))).cpu().contiguous()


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
    dummy=t.zeros((1,224,224,3),dtype=t.uint8)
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
