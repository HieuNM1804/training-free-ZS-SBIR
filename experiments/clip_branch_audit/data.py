"""Deterministic query sample independent of labels or model performance."""
from pathlib import Path
import hashlib,json,torch
P=Path('/kaggle/working/clip-rank')

def sample_paths(split,coverage,count=512):
    root=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    classes=set(json.loads((P/'sketchy/classes.json').read_text())[split])
    paths=[]
    for shard in range(4):
        names,_,extra=torch.load(root/f'tu-sketch-{shard}.pt',weights_only=True)
        assert extra is None
        paths.extend(n for n in names if Path(n).parent.name in classes)
    assert hashlib.sha256('\n'.join(paths).encode()).hexdigest()==coverage['sketch']['path_sha256']
    order=sorted(range(len(paths)),key=lambda i:hashlib.sha256(paths[i].encode()).hexdigest())[:count]
    return [paths[i] for i in order],torch.tensor(order)

def parameter_hash(model):
    digest=hashlib.sha256()
    for p in model.parameters():digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()
