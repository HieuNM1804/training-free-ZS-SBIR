"""Matched class and within-source checks for two native vocabularies."""
from pathlib import Path
import json,hashlib
from .role_readspread_report import W,d,np

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
p=Path(__file__).parent

def main():
    r=np.load(d/'native_support.npz');s=r['s'];y=r['g'][s];assert len(s)==14179 and len(r['g'])==17100
    names=json.loads((d.parent/'ext1-visual-error-audit/results/zero.json').read_bytes())['classes']
    j=json.loads((d/'role_b1coverage.json').read_bytes())['indices'];ids=np.load(p/'native_ids.npy')
    tk=p.parent/'fixed_prefix_routing/tokens.json';assert sha(tk)==r['tok'] and sha(p/'native_ids.npy')==r['ids']
    loc={int(x):i for i,x in enumerate(ids)}
    w,z=zip(*[(i,loc[a[5]]) for i,a in enumerate(json.loads(tk.read_bytes())['ids'][0]) if len(a)==8 and a[5] in loc]);assert len(w)==355
    inside=np.array([j[x.lower().replace('_',' ')] in w for x in names]);print('inside',inside.sum())
    def stat(tag,x,y0=y):
        n=np.bincount(y0,minlength=25);v=np.bincount(y0,weights=x,minlength=25)
        valid=(W@n)>0;ci=100*(W[valid]@v)/(W[valid]@n)
        print(tag,len(x),round(ci[0],5),np.round(np.quantile(ci[1:],[.025,.975]),5),'positive',sum(v>0),'of',sum(n>0))
    effects=[];base=[];scores=[]
    for i,k in enumerate('WN'):
        stem='role_'+'bn'[i]+'sharedcomp';file=d/(stem+'.npz');v=np.load(file)
        assert v['ref']==sha(d/'native_support.npz') and v['ck']==r['ck'] and v['dev']==str(i)
        assert v['code']==sha(p/'role_bsharedcomp.py') and v['entry']==sha(p/(stem+'.py'))
        C=v['idx'];np.testing.assert_array_equal(C,[w,z][i]);x=v['ap'].T
        assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1.00000001
        print(k,sha(file),str(v['gpu']),100*x.mean(1));A,H,F,U,P,R=x[:6];base.append(A);scores.append(F)
        for key,a in [(k,F)]+([('B',x[-1])] if not i else []):
            dx=abs(a-r[key][:,0]);print(key,'MAE/max',dx.mean(),dx.max());assert dx.mean()<2e-5
        top=r[k+'qt'];print('shapes',top.shape,v['a'].shape,v['b'].shape)
        print('mass',np.quantile(v['a'],[.1,.5,.9]),np.quantile(v['b'],[.1,.5,.9]))
        keep=np.isin(top,C);effects.append(np.stack([H-A,F-H,R-A,F-R,F-P,F-R-H+A,F-A]))
        for tag,arr in zip(['H-A','F-H','R-A','F-R','F-P','interact','F-A','F-U'],[*effects[-1],F-U]):stat(tag,arr)
        for tag,m in [('top-shared',keep),('top-other',~keep),('in-class',inside[y]),('out-class',~inside[y])]:
            for name,arr in zip(['H-A','F-H','F-P','F-A'],[H-A,F-H,F-P,F-A]):stat(tag+' '+name,arr[m],y[m])
        counts=np.stack([np.bincount(s[m],minlength=len(r['g'])) for m in (keep,~keep)])
        ok=np.where(counts.min(0)>0)[0]
        for tag,arr in [('H-A',H-A),('F-H',F-H),('F-P',F-P),('F-A',F-A)]:
            sums=np.stack([np.bincount(s[m],weights=arr[m],minlength=len(r['g'])) for m in (keep,~keep)])
            means=sums[:,ok]/counts[:,ok];stat('paired other minus shared '+tag,means[1]-means[0],r['g'][ok])
            if tag in ('F-A','H-A'):
                v0=means[1]-means[0];label=r['g'][ok];n=np.bincount(label);tot=np.bincount(label,weights=v0)
                assert n.min()>0
                loo=100*(tot.sum()-tot)/(n.sum()-n)
                print('source-weighted LOO range and macro',np.round([loo.min(),loo.max(),100*np.mean(tot/n)],5))
                same=counts[0,ok]==counts[1,ok];stat('equal numbers of sketches',v0[same],label[same])
                pairs=counts[0,ok]*counts[1,ok]
                stat('weight all pairs',np.repeat(v0,pairs),np.repeat(label,pairs))
    err=abs(base[1]-base[0]);print('common MAE/max',err.mean(),err.max());assert err.mean()<2e-6
    for tag,arr in zip(['H-A','F-H','R-A','F-R','F-P','interact','F-A'],effects[1]-effects[0]):stat('Z-W '+tag,arr)
    for k,name in enumerate(names):
        m=y==k;print(name,inside[k],sum(m),np.round(100*np.array([base[0][m].mean(),scores[0][m].mean(),scores[1][m].mean(),*(effects[1]-effects[0])[:2,m].mean(1)]),3))
    for label,m in [('inside',inside[y]),('outside',~inside[y])]:
        for tag,arr in zip(['H-A','F-H','R-A','F-R','F-P','interact','F-A'],effects[1]-effects[0]):stat(label+' Z-W '+tag,arr[m],y[m])
if __name__=='__main__':main()
