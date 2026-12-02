"""Read only original CLIP cache tensors and audit exact full-split coverage."""
from pathlib import Path
import hashlib, json, sys, torch
import os
P=Path(os.environ.get('SBIR_DATA_ROOT','/kaggle/working/clip-rank'))
sys.path.insert(0,str(P))
from kd_eval import _retrieval_metrics

def load_split(split):
    assert split in ['sketchy_1','sketchy_2','tuberlin']
    root=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    shards={}
    for worker in [0,1]:
        report=json.loads((root/f'original-worker-{worker}.json').read_text())
        assert not report['augmentation'] and not report['gradients'] and not report['training']
        shards.update({(r['role'],r['shard']):r['sha256'] for r in report['rows']})
    tensors={};labels={};manifest={}
    for role in ['sketch','photo']:
        paths=[];features=[]
        for shard in range(4):
            path=root/f'tu-{role}-{shard}.pt'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==shards[(role,shard)]
            names,values,extra=torch.load(path,weights_only=True)
            assert extra is None and len(names)==len(values)
            selected=[i for i,n in enumerate(names) if Path(n).parent.name in classes]
            paths.extend(names[i] for i in selected);features.append(values[selected])
        assert len(paths)==len(set(paths))
        actual={str(f) for c in classes for f in (root/'input'/role/c).iterdir() if f.is_file()}
        assert actual==set(paths), 'Full split coverage mismatch'
        assert all(Path(f).suffix.lower() in ['.png','.jpg','.jpeg','.bmp'] for f in paths)
        values=torch.cat(features).float()
        assert values.shape==(len(paths),512) and torch.isfinite(values).all()
        assert torch.allclose(values.norm(dim=-1),torch.ones(len(values)),atol=1e-5,rtol=1e-5)
        tensors[role]=values.cuda()
        labels[role]=torch.tensor([classes.index(Path(n).parent.name) for n in paths])
        assert labels[role].unique().numel()==len(classes)
        manifest[role]=dict(count=len(paths),path_sha256=hashlib.sha256('\n'.join(paths).encode()).hexdigest())
    return tensors['sketch'],tensors['photo'],labels['sketch'],labels['photo'],manifest
