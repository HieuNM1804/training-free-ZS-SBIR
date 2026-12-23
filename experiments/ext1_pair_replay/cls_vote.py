"""Extract only the three preregistered Ext-1 arrays from existing readouts."""
import io,json,zipfile,hashlib,torch,numpy as np
from pathlib import Path
p=Path(__file__).resolve();root=p.parents[2];d=root/'docs/results/ext1-pair-replay';old=root.parent/'text-only-mmr/docs/results'
sha=lambda x:hashlib.sha256(x).hexdigest()

def fetch(key,part,expected):
    with zipfile.ZipFile(old/key/'evidence.zip') as a:
        f=key+'/sketchy_1';raw=a.read(f+'-'+part+'.pt');assert sha(raw)==expected
        meta=json.loads(a.read(f+('' if part=='features' else '-'+part)+'.json'))
        assert meta['parameter_sha256']=='0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0'
        assert meta['split']=='sketchy_1' and not any(meta[k] for k in ('gradients','augmentation','training'))
        r=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu');paths=r['paths']
        assert len(paths)==len(set(paths))==1024 and paths==sorted(paths,key=lambda s:sha(s.encode()))
        return r

a='layer-evidence-v1';b='last-block-causal-v1'
s=fetch(a,'sketch','6ac71d7570174f45ca6b6602949c0bd2c93d99f3928ca53bfca01289ee3a7055')
g=fetch(a,'photo','6a1d7de112251e117ab05c261815c8979558fe47ae7e45d2560c2f568fbf7a37')
r=fetch(b,'features','e5a71a64bad80ac6b1b5fd11c364c15762953daf25b340fe0c4d5b7fa92294d7')
assert s['paths']==r['paths'] and torch.equal(s['native'],r['features']['native'])
y,c=[np.unique([Path(k).parent.name for k in o['paths']],return_inverse=True) for o in (s,g)]
assert len(y[0])==25 and np.array_equal(y[0],c[0]);ids=r['indices'].numpy()
assert np.array_equal(y[1],np.load(d/'word_collision.npz')['y'][ids])
keys=list(r['features']);X=np.stack([r['features'][k].numpy() for k in keys]);G=g['native'].numpy()
for x in [X,G]:np.testing.assert_allclose(np.linalg.norm(x,axis=-1),1,atol=2e-6)
print(X.shape,G.shape,keys)
out=d/'cls_vote.npz';np.savez_compressed(out,X=X,G=G,y=y[1],c=c[1],keys=keys,ids=ids,code=sha(p.read_bytes()))
print(sha(out.read_bytes()))
