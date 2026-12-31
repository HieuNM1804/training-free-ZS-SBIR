"""Locked external comparison. Only evaluation sees the relevance labels."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os
if sys.platform == 'linux':
    import offline
else:
    from types import SimpleNamespace
    offline=SimpleNamespace(blocked_net=[])
import json, time, hashlib, os
from importlib.metadata import version
import torch as t
import numpy as np
from PIL import Image
from tf_sbir import data, metrics
from visual import VisionTransformer
from encoder import encode


C = json.loads((HERE / 'config.json').read_bytes())
INPUT = Path('/kaggle/input/datasets/b20dccn616nguynhutun')
CLOCK = time.monotonic()

def log(*args):
    print(round(time.monotonic()-CLOCK, 1), *args, flush=True)

class Images:
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, j):
        with Image.open(self.paths[j]) as img:
            return t.from_numpy(np.array(img.convert('RGB').resize((224,224), Image.Resampling.BILINEAR), dtype=np.uint8))

def load():
    t.manual_seed(C['seed'])
    t.set_num_threads(1)
    t.set_float32_matmul_precision('highest')
    t.backends.cuda.matmul.allow_tf32 = t.backends.cudnn.allow_tf32 = False
    ck = Path(os.environ.get('FP_CLIP',HERE.parent/'ViT-B-32.pt'))
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == C['checkpoint']
    weights = {k[7:]:v for k,v in t.jit.load(str(ck),map_location='cpu').state_dict().items() if k.startswith('visual.')}
    model = VisionTransformer(224,32,768,12,12,512)
    model.load_state_dict(weights,strict=True)
    return model.float().eval().requires_grad_(False).cuda()

def ranked(scores):
    order = scores.argsort(dim=1, descending=True, stable=True)
    rank = t.linspace(.9,-.9,scores.size(1),device=scores.device).expand_as(scores)
    return t.empty_like(scores).scatter_(1,order,rank)

def collect(root, names, role):
    files, labels = data.collect_paths(root, names, role)
    rows = sorted(zip(map(Path, files), labels.tolist()),key=lambda row:row[0].relative_to(root).as_posix())
    paths, labels = zip(*rows)
    ids = '\n'.join(p.relative_to(root).as_posix() for p in paths)
    return paths, t.tensor(labels), hashlib.sha256(ids.encode()).hexdigest()

