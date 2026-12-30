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
    # Post-hoc diagnostic, no updates to retrieval.
    fp=V[:,1];dd=V[:,3];res=fp-(fp*dd).sum(1,True)*dd
    data=[];a=dict(a)
    for j,ids in enumerate(I['ids']):
        Z=T[t.as_tensor(ids[32:].astype('int64'),device='cuda')].reshape(240,2,-1)
        contrast=(Z[:,0]-Z[:,1]).T
        # Preserve the exact word pair and change only the post hoc evaluator reference.
        same=(y==y[j]);same[j]=False
        S=fp@contrast
        own=S[j].sign();other=S[t.as_tensor(same,device='cuda')].sign()
        orig=a['ap'][:,3,2*(int(sys.argv[1])-1)]*100
        gap=np.abs(orig[same]-orig[j]);rows=[]
        for radius in (2,5,10):
            sel=t.tensor(gap<=radius,device='cuda')
            rows.append(other[sel].sum(0))
        rows.append(t.tensor([(gap<=k).sum() for k in (2,5,10)],device='cuda').repeat_interleave(80))
        data.append(t.stack(rows).short().cpu().numpy())
    tmp=out/'temp_matched.npz';np.savez_compressed(tmp,val=np.asarray(data),idx=a['idx'],ap=a['ap'][:,3,2*(int(sys.argv[1])-1)])
    tmp.replace(out/'matched1081.npz')
