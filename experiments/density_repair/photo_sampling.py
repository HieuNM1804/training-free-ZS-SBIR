"""Existing hash-ordered photo sample for evaluation only, never inference."""
from pathlib import Path
import hashlib,json,torch
P=Path("/kaggle/working/clip-rank")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def photo_sample(split):
    root = P / ('tuberlin' if split == 'tuberlin' else 'sketchy')
    classes = json.loads((P / 'sketchy/classes.json').read_text())[split]
    known = {}
    for worker in [0, 1]:
        r = json.loads((root / f'original-worker-{worker}.json').read_text())
        assert not r['augmentation'] and not r['training'] and not r['gradients']
        known.update({(v['role'], v['shard']): v['sha256'] for v in r['rows']})
    paths, features, hashes = [], [], {}
    for shard in range(4):
        p = root / f'tu-photo-{shard}.pt'; hashes[p.name] = sha(p); assert hashes[p.name] == known['photo', shard]
        names, values, extra = torch.load(p, weights_only=True, map_location='cpu'); assert extra is None
        selected = [i for i, name in enumerate(names) if Path(name).parent.name in classes]
        paths.extend(names[i] for i in selected); features.append(values[selected])
    features = torch.cat(features)
    assert len(paths) == len(set(paths))
    expected = {str(p) for c in classes for p in (root / 'input/photo' / c).iterdir() if p.is_file()}
    assert set(paths) == expected
    def key(i):
        p = Path(paths[i]); return hashlib.sha256(('/'.join(p.parts[-3:])).encode()).hexdigest()
    indices = sorted(range(len(paths)), key=key)[:1024]
    return [paths[i] for i in indices], features[indices], dict(shards=hashes, total=len(paths), indices=indices,
            full_path_sha256=hashlib.sha256('\n'.join(paths).encode()).hexdigest())
