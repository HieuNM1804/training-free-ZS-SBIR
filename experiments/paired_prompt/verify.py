from pathlib import Path
import json,hashlib,numpy as np
root=Path(__file__).resolve().parents[2];p=Path(__file__).parent;d=root/'docs/results/paired-prompt'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def report():
    path=p/'transfer-lock.json';digest=sha(path);assert digest=='bc3632ee2fa6ded2df172df9400c9c34e3c9486647cb40647250813d25d1e240'
    lock=json.loads(path.read_bytes());modes=lock['modes']
    for f,h in lock['files'].items():assert sha(root/f)==h,f
    assert sha(d/'goal23_pooling.npz')=='e1986fc76ab2de3ef23b346425a679f4c491e8eba83ece343532b7366e05e853'
    a=np.load(d/'goal23_pooling.npz');z=np.load(d/'goal23_depth.npz');assert z['code']==sha(p/'depth.py') and z['cache']==a['cache']
    assert z['high']<2e-6 and a['errors'].max()<1e-6
    v=z['info'].astype(float);r=a['result'][[list(a['mode']).index(k) for k in modes]].astype(float)
    assert list(z['modes'][:4])==modes
    np.testing.assert_allclose(v[:4,:,:2].sum(2),r[:,:,0],atol=1.e-6,rtol=0)
    np.testing.assert_allclose(v[:,:,2]-v[:1,:,2],v[:,:,3]-v[:,:,4])
    print('head, rest, counts, in, out',v.mean(1));print('arithmetic - unit, linear - arithmetic mAP',100*(v[[1,4],:,:2].sum(2)-v[[2,1],:,:2].sum(2)).mean(1))
    print('maximum score discrepancy',z['high'],'AP discrepancy',abs(v[:4,:,:2].sum(2)-r[:,:,0]).max())
    results=[r.mean(1)[:,:2]]
    for k in ['sketchy_2','tuberlin']:
        x=json.loads((d/(k+'.json')).read_bytes());assert x['lock']==digest and x['modes']==modes and x['split']==k and x['coverage']==lock['coverage'][k] and x['max_error']<1e-6
        s=np.array(x['scores']);assert s.shape==(4,2) and np.all((0<=s)&(s<=1));results.append(s)
        np.testing.assert_allclose(s[1,0]-s[:,0],np.array(x['deltas'])[:,0],atol=1e-10)
        print(k,x['deltas'],x['max_error'])
    t=np.array(results)*100;print(modes,t);print('mean',t[:,:,0].mean(0),'delta',t[:,1,0]-t[:,0,0]);print('vs previous z',t[:,1,0]-[78.01377,74.43008,74.28831])
if __name__=='__main__':report()
