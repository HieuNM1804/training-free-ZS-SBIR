from pathlib import Path
import sys,numpy as np,json,hashlib,torch as t
out=Path('split'+sys.argv[1]);sys.path.insert(0,'image')
sys.path.insert(0,'image/audit')
exec(Path('image/run.py').read_text().split('from launch import')[0])
from experiments.one_sketch.paths import banks
with t.inference_mode():
    t.backends.cuda.matmul.allow_tf32=False
    a=np.load(out/'frozen.npz');y=a['y'];V=t.tensor(a['V'],device='cuda');n=len(y)
    assert len(set(a['src']))==n and np.all(np.bincount(y)==40)
    c=n//40
    ck,=__import__('pathlib').Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
    T,_=banks(t.jit.load(str(ck),map_location='cpu').state_dict(),3610)
    assert hashlib.sha256((out/'frozen.npz').read_bytes()).hexdigest()==json.loads((out/f'{n:05}.json').read_bytes())['input_sha']
    I=np.load(out/'words1078.npz');assert np.array_equal(I['idx'],a['idx'])
    fp=V[:,1];dd=V[:,3];ap=a['ap'][:,3,2*(int(sys.argv[1])-1)]
    data=[]
    for j,ids in enumerate(I['ids']):
        Z=T[t.as_tensor(ids[32:].astype('int64'),device='cuda')].reshape(240,2,-1)
        contrast=(Z[:,0]-Z[:,1]).T
        ix=np.r_[j,np.flatnonzero((y==y[j])&(np.arange(n)!=j))]
        r=t.as_tensor(ix,device='cuda');u=(fp[r]@contrast).sign();v=(dd[r]@contrast).abs()<0.001
        match=t.as_tensor(np.abs(ap[ix]-ap[j])<=0.05,device='cuda')[:,None]
        rows=[u[0],v[0]]
        for mask in (v&match,v,match.expand_as(v),t.ones_like(v)):
            rows.extend([mask[1:].sum(0),(mask[1:]*u[1:]).sum(0)])
        data.append(t.stack(rows).to(t.int8).cpu().numpy())
    tmp=out/'tmp1082.npz';np.savez_compressed(tmp,val=np.asarray(data),idx=a['idx']);tmp.replace(out/'words1082.npz')
