"""Confirm the selected grid index of every sketch against the old FP-vs-photo study."""
import hashlib,json
from pathlib import Path
import numpy as np

def sha(data):
    return hashlib.sha256(data).hexdigest()

def verify(j):
    root=Path(__file__).parent
    old=json.loads((root/f'phmax_summary_{j}.json').read_bytes())
    now=json.loads(Path(f'oracle_text_scores_{j}.json').read_bytes())
    rows=Path(f'oracle_text_rows_{j}.npz')
    with rows.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==now['cache']
    with np.load(rows) as z:
        a=z['stats'][:,0,0,1:50,0]
        ids=a.argmax(1).astype('uint8')
        tie=int(((a==a.max(1,keepdims=True)).sum(1)>1).sum())
    assert len(ids)==old['n'] and tie==old['ties']
    assert sha(ids.tobytes())==old['patch_sha']
    with np.load(f'p376_ce{j}.npz') as z:
        assert str(z['rgb'])==old['rgb']
    return dict(n=len(ids),ties=tie,grid_sha256=old['patch_sha'],match=True)

if __name__=='__main__':
    path=Path('oracle_text_ids_both.json')
    path.write_text(json.dumps({j:verify(j) for j in '12'}))
    print(path,sha(path.read_bytes()),flush=True)
    print('DONE')
