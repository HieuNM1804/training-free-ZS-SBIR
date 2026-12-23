"""Replay predeclared per-sketch actions using existing full-gallery Kaggle runs."""
from pathlib import Path
import hashlib,json
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'docs/results/paired-prompt'
old=root.parent/'semantic-witness-partitions'
d=old/'docs/results/ext1-pair-replay'
p=old/'experiments/ext1_pair_replay'
manifest={}
def digest(path):
    key=path.relative_to(root.parent).as_posix()
    manifest[key]=hashlib.sha256(path.read_bytes()).hexdigest()
    return manifest[key]
def read(name):
    f=d/(name+'.npz');digest(f)
    return np.load(f,allow_pickle=False)
def decisions(first_b,prob_b,first_w,first_z,early_z):
    return ((first_b!=first_w)&(prob_b>.5),(early_z!=first_z[:,None]).all(1))

def run():
    digest(Path(__file__).resolve());digest(out/'plan.md')
    ref=read('native_support');h=digest(d/'native_support.npz')
    assert h.startswith('a37588f82f') and ref['ck'].item().startswith('40d3657159')
    z={}
    for k in 'bn':
        for job in ['tailword','specsingle']+(['selecttime'] if k=='n' else []):
            name='role_'+k+job;f=read(name)
            assert f['ref']==h and f['ck']==ref['ck'] and f['dev']==str(int(k=='n'))
            assert f['code']==digest(p/('role_b'+job+'.py')) and f['caller']==digest(p/(name+'.py'))
            z[k+job]=f
    B,W,Z,V=[z[k] for k in ('btailword','bspecsingle','ntailword','nspecsingle')]
    for a,b in ((B,W),(Z,V)):
        assert a['idx'].shape==(14179,33) and np.array_equal(a['idx'],b['idx'])
        assert (np.diff(np.sort(a['idx'].astype(int),axis=1),axis=1)>0).all()
    np.testing.assert_array_equal(Z['ap'].astype('f'),V['ap'])
    np.testing.assert_array_equal(Z['conditional'][:,:,0].astype('f'),V['conditional'])
    b=B['idx'][:,0];w=ref['Wqt'];n=ref['Nqt'];np.testing.assert_array_equal(n,Z['idx'][:,0])
    early=z['nselecttime']['idx'][1,:,:2]
    majority=B['prob'][:,0]>.5;diff=b!=w
    gate,late=decisions(b,B['prob'][:,0],w,n,early)
    np.savez_compressed(out/'masks.npz',gate=gate,late=late)
    f=read('role_b1spectrum_w');assert f['ref']==h and f['code']==digest(p/'role_b1spectrum_w.py')
    assert f['body']==digest(p/'role_b1spectrum.py') and f['err'].max()<1e-6
    assert np.array_equal(f['g'],ref['g']) and np.array_equal(f['src'],ref['s'])
    A,D,N=[ref[k][:,0].astype(float) for k in 'BWN'];alt=f['ap'][1].astype(float)
    np.testing.assert_array_equal(f['ap'][-1],D)
    y=ref['g'][ref['s']];assert len(y)==14179 and len(ref['g'])==17100 and len(np.unique(y))==25
    print('Reference B W Z B-query/W-photo',100*np.array([A,D,N,alt]).mean(1))
    rows=[]
    def stat(label,x,mask=None):
        if mask is None:mask=np.ones(len(y),bool)
        ids,c=np.unique(y[mask],return_inverse=True);nc=len(ids)
        counts=np.bincount(c);sums=np.bincount(c,weights=x[mask].astype(float))
        draw=np.random.default_rng(42).integers(nc,size=(5000,nc))
        ci=np.quantile(100*sums[draw].sum(1)/counts[draw].sum(1),[.025,.975]);m=100*x[mask].mean()
        rows.append((label,int(mask.sum()),nc,m,*ci,int((sums>0).sum())))
        print(f'{label:29} {mask.sum():5} {nc:2}  {m:8.4f} [{ci[0]:8.4f}, {ci[1]:8.4f}] {sum(sums>0):2}')
    print('gate, disagreement, late counts',gate.sum(),diff.sum(),late.sum())
    for key,mask in [('rule',gate),('any disagreement',diff),('any majority',majority),('reverse',~gate),('random expectation',gate.mean())]:
        effect=(A-D)*mask
        stat(key+' - W',effect)
        if key=='rule':
            stat('rule mAP',D+effect);stat('rule - B',D+effect-A)
            stat('rule - random',effect-(A-D)*gate.mean());stat('fixed W photos - W',(alt-D)*mask)
            stat('B - W within gate',A-D,mask)
    base=Z['ap'][:,0];cond=Z['conditional'][:,:,0];r=Z['ap']
    stat('stable baseline Z',base);stat('stable minus official Z',base-N)
    effect=late*(cond[:,1]-base)
    for key,x in [('late mAP',base+effect),('late - stable',effect),('late raw - stable',late*(r[:,1]-base)),('late second - stable',late*(cond[:,2]-base)),('always omit first',cond[:,1]-base),('random expectation Z',late.mean()*(cond[:,1]-base)),('oracle within late',effect.clip(min=0)),('oracle any top1',(cond[:,1]-base).clip(min=0)),('oracle any of 33',np.maximum(cond.max(1),r.max(1))-base)]:stat(key,x)
    stat('late - random',effect-late.mean()*(cond[:,1]-base))
    # Label-based audit only below this line. No class-specific mask is used in a method.
    labels=d.parent/'ext1-visual-error-audit/results/zero.json';meta=d/'role_b1coverage.json'
    digest(labels);digest(meta);names=json.loads(labels.read_bytes())['classes'];t=json.loads(meta.read_bytes())['indices']
    ids=np.array([t[s.lower().replace('_',' ')] for s in names]);u,v=[read('role_'+j+'sharedcomp')['idx'] for j in 'bn']
    trans=dict(zip(u,v));rest=np.setdiff1d(np.arange(32875),v)
    near=np.array([trans.get(i,-1) if i<601 else rest[i-601] for i in ids])
    allb=(ids[y]>=0)&(ids[y]<601);allz=near[y]>=0
    assert (allb.sum(),allz.sum())==(10214,13105) and np.all(near[ids<0]<0)
    def locate(index,truth):
        same=index.astype(int)==truth[:,None];return same.any(1),1+same.argmax(1)
    ok,j=locate(B['idx'],ids[y]);ok&=allb
    nz,k=locate(Z['idx'],near[y]);nz&=allz
    ix=np.arange(len(y));a=B['ap'];w0=W['ap'].astype(float);wc=W['conditional'].astype(float)
    for label,X,target in [('B',a,A),('W',w0,D),('Z',r,N)]:
        assert X.shape==(len(y),34) and np.isfinite(X).all() and X.min()>=0 and X.max()<=1
        print('stable vs reference abs mean, max',label, np.abs(X[:,0]-target).mean(),np.abs(X[:,0]-target).max())
    print('max width of raw numerical interval',float(W['maxbound']),float(V['maxbound']))
    print('eligible B Z; missing B Z',allb.sum(),allz.sum(),sum(allb&~ok),sum(allz&~nz))
    for label,m in [('BW',ok),('joint',ok&nz)]:
        for txt,x in [('before',w0[:,0]-a[:,0]),('fixed',w0[ix,j]-a[ix,j]),('renorm',wc[ix,j]-a[ix,j]),('renorm - fixed',wc[ix,j]-w0[ix,j]),('cost W - B',w0[:,0]-a[:,0]-w0[ix,j]+a[ix,j])]:stat(label+' '+txt,x,m)
        if label=='joint':
            stat('joint cost Z fixed',base-r[ix,k],m);stat('joint cost Z renorm',base-cond[ix,k],m)
            stat('joint Z - W after renorm',cond[ix,k]-wc[ix,j],m)
    for key,x,sel,total in [('W-B fixed',w0[ix,j]-a[ix,j],ok,allb),('W-B renorm',wc[ix,j]-a[ix,j],ok,allb),('Z AP fixed',r[ix,k],nz,allz),('Z AP renorm',cond[ix,k],nz,allz)]:
        miss=(total&~sel).sum();low=0 if key.startswith('Z') else -1
        print('missing-case bounds',key,100*(x[sel].sum()+miss*np.array([low,1]))/total.sum())
    import csv
    with (out/'replay.csv').open('w',encoding='utf8',newline='') as fp:
        csv.writer(fp).writerows([['name','queries','classes','points','low95','high95','positive_classes'],*rows])
    (out/'inputs.json').write_text(json.dumps(manifest,sort_keys=True,indent=2),encoding='utf8')
if __name__=='__main__':run()
