"""One-way photo ingestion, then one RGB in and one score table out."""
from pathlib import Path
import ctypes as ct
import errno, json, os, struct, sys, time
import torch as t
import tabulate
import numpy as np
import cv2
from torch.nn.functional import normalize
from .menu import encode, tables, Q, P, PAIRS
from .b1 import query
from tf_sbir.explicit_prompt_geometry import rebuild
from experiments.ext1_pair_replay.refine_descriptor import normalized_evidence
from baselines.text601_k8_sum.native_clip import build_model
from tf_sbir.data import CLIP_MEAN, CLIP_STD
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA, check_file

PIXELS = 224 * 224 * 3
MODES=['CLIP']+[f'{b}:{q}:{p}' for b in ('B1','z','Z') for q,p in PAIRS]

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
    def __init__(self,model,count):
        self.visual=model.visual
        self.mean,self.std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
        self.features=t.cat([self.encode(receive(PIXELS*min(64,count-i))) for i in range(0,count,64)])
        self.err={}; self.banks={}; self.photo={}; self.public={}
        self.mass=t.empty(33121,device='cuda')
        self.mass[:601]=1/1202; self.mass[601:]=1/65040
        for role,keys in enumerate((Q,P)):
            for key in keys:
                pub,nat,extra=tables(role,key)
                a,err1=encode(model,pub); b,err2=encode(model,nat)
                self.err[str(role)+key]=[err1,err2]
                self.public[role,key]=a
                both=t.cat([a,b[extra.cuda()]])
                if role:
                    for name,bank,gpu in [('Z',b,0),('z',both,1)]:
                        dst=t.empty(count,len(bank),device=f'cuda:{gpu}')
                        for i,x in enumerate(self.features.split(256)):
                            logits=100*(x@bank.T)
                            y=logits.softmax(-1) if name=='Z' else normalized_evidence(logits,self.mass)
                            dst[i*256:i*256+len(x)].copy_(y)
                        self.photo[name,key]=dst
                else:
                    self.banks['Z',key]=b; self.banks['z',key]=both
                print('bank',role,key,err1,err2,file=sys.stderr,flush=True)
        self.geo=[rebuild(self.public[0,q],self.public[1,p]) for q,p in PAIRS]

    def encode(self,x):
        rgb = x.cuda().permute(0,3,1,2).contiguous().float()/255
        return normalize(self.visual((rgb-self.mean)/self.std).float(),dim=1)

    def scores(self, x):
        if x.shape != (1,224,224,3): raise ValueError('exactly one sketch')
        q = self.encode(x)[0]
        scores=[self.features@q]
        for geom in self.geo:
            scores.append(self.features@query(geom,q[None],601,30.)[0])
        for name,gpu in [('z',1),('Z',0)]:
            qs=[]
            for key in Q:
                logits=100*(self.banks[name,key]@q)
                qs.append(logits.softmax(0) if name=='Z' else normalized_evidence(logits,self.mass))
            mat=t.stack(qs).to(f'cuda:{gpu}')
            per_p=[(self.photo[name,key]@mat.T).to(q.device) for key in P]
            scores.extend(t.stack(per_p,dim=2).permute(1,2,0).flatten(0,1).unbind())
        return t.stack(scores).contiguous().cpu()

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
    index=Index(model,n)
    dummy=t.ones((1,224,224,3),dtype=t.uint8)
    index.scores(dummy).numpy().tobytes()
    meta=dict(modes=MODES,eot_error=index.err,photos=n,checkpoint=CHECKPOINT_SHA,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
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
