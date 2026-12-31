"""All diagnostic comparisons take place after worker exit."""
from experiments.one_sketch.paths import banks
import hashlib

def measure_domains(out,e,t,np,part):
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
        hard=[];uniform=[];other=[];rivals=[]
        for i,k in enumerate(y):
            dev=fold;test=~fold
            pos=np.where((y==k)&test&(np.arange(n)!=i))[0]
            pool=np.where(dev&(y!=k))[0]; wrong=pool[np.argmax(sp[i,3,pool])];j=y[wrong]
            rivals.append(j);hard.append(auc(i,pos,np.where(test&(y==j))[0]))
            uniform.append(auc(i,pos,np.where(test&(y!=k))[0]))
            other.append(auc(i,pos,np.where(test&(y!=k)&(y!=j))[0]))
        # Difficulty uses only the discovery reference fold, excluding same-source.
        discovery=[]
        for i,k in enumerate(y):
            rows=np.flatnonzero(fold & (np.arange(n)!=i))
            r=rows[np.argsort(-sp[i,3,rows],kind='stable')]
            hit=y[r]==k
            discovery.append(float((hit.cumsum()/(1+np.arange(len(r))))[hit].mean()))
        dest=out/f'{n:05}.npz'
        np.savez_compressed(dest,hard=hard,uniform=uniform,other=other,rival=rivals,discovery=discovery,
                            **{k:a[k] for k in ['idx','src','y','ap','dt']})
        e.save(dest.with_suffix('.json'),dict(n=n,sha=e.digest(dest.read_bytes()),input_sha=e.digest((out/'frozen.npz').read_bytes())))
        e.save(out/'done.json',dict(n=n,part=part))
