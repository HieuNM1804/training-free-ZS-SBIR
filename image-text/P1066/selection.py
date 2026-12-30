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
    q=(90*(V[:,2]@T.T)).softmax(1); u=(90*(V[:,3]@T.T)).softmax(1)
    ss=t.stack([V[:,0]@V[:,0].T,V[:,1]@V[:,1].T,V[:,2]@V[:,3].T,q@u.T],1).cpu().numpy()
    sp=a['scores']; assert sp.shape==ss.shape==(n,4,n)
    same=t.stack([V[:,0]@V[:,0].T,V[:,1]@V[:,1].T,V[:,2]@V[:,2].T,q@q.T],1).cpu().numpy()
    X=np.stack([ss,sp,same]);fold=np.arange(n)<12*c
    def auc(i,x,z):
        delta=X[:,i][:,:,x,None]-X[:,i][:,:,None,z]
        return (np.sign(delta).mean((-1,-2))+1)*50
    ref=np.load(out/f'{n:05}.npz');assert hashlib.sha256((out/'frozen.npz').read_bytes()).hexdigest()==json.loads((out/f'{n:05}.json').read_bytes())['input_sha']
    sel=[];ap=[];rivals=[]
    for i,k in enumerate(y):
        z=np.flatnonzero(fold & (y!=k));d=np.flatnonzero(fold & (np.arange(n)!=i));ps=np.flatnonzero((~fold)&(y==k)&(np.arange(n)!=i))
        focus=[];difficulty=[];opp=[]
        for m in (sp[i,3],sp[i,1],sp[i,0],ss[i,3],ss[i,1]):
            j=y[z[np.argmax(m[z])]];opp.append(j);focus.append(auc(i,ps,np.where((~fold)&(y==j))[0]))
            hit=y[d[np.argsort(-m[d],kind='stable')]]==k;difficulty.append((np.cumsum(hit)/(1+np.arange(len(hit))))[hit].mean())
        sel.append(focus);ap.append(difficulty);rivals.append(opp)
    np.testing.assert_allclose(ref['hard'],np.array(sel)[:,0]);np.testing.assert_allclose(ref['discovery'],np.array(ap)[:,0]);np.testing.assert_array_equal(ref['rival'],np.array(rivals)[:,0])
    np.savez_compressed(out/'selection.npz',auc=sel,ap=ap,y=y,rivals=rivals)
