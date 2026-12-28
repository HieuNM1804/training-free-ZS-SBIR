from launch import *
import numpy as np,importlib.util
p=C.parents[2]/'visual-dot-reference/experiments/visual_dot_reference/check.py'
spec=importlib.util.spec_from_file_location('reference',p);ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
def dataset():
    ref.inspect_code(); y,d=ref.load()
    rows=[]
    for i in range(2):
        with np.load(ref.S/str(i)/'paired.npz')as z:
            rows.extend(z['sketches']);names=list(z['classes'])
    seq=np.argsort(rows); ids=np.array(rows)[seq];src,u=np.unique([t.rsplit('-',1)[0] for t in ids],return_inverse=True)
    assert len(src)==2500
    return ids,y[seq],u,names,{k:v[seq] for k,v in d.items()}
def pair(a,b,vis,y,u):
    x=a[:,0]-b[:,0];e=a[:,2]==0;f=b[:,2]==0;v=vis[:,2];c=e&f
    g=np.bincount(y,weights=x);n=np.bincount(y);W=np.random.default_rng(42).multinomial(25,np.full(25,.04),size=10000)
    def boot(z):
        s=np.bincount(y,weights=z);return [z.mean(),*np.quantile(W@s/(W@n),[.025,.975])]
    def stats(t,r):
        g=np.bincount(u,weights=(r[:,2]>=100))[u]>0
        return [int(l.sum()) for l in [t,t&(v==0),t&(v<20),t&(v>=100),t&g]]
    return dict(dot=stats(e,a),cos=stats(f,b),shared=stats(c,a),delta=boot(x),from_empty=boot(x*f),rest=boot(x*~f),both_empty_loss=[float(((100-z[:,0])*c).mean()) for z in [a,b]],up_down=[int((x>0).sum()),int((x<0).sum())],delta_nonempty=boot(x*~(e|f)),over_half=boot(x*f-.5*x))
if __name__=='__main__':
    ids,y,u,cls,d=dataset(); out={}
    for a,b,v in [('DotR','Unit','Route'),('DotF','UnitFP','FP')]:
        out[a]=pair(d[a],d[b],d[v],y,u)
    print(out);(R/'archive.json').write_text(json.dumps(out,indent=2))
