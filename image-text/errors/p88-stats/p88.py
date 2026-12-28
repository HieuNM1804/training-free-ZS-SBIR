"""Offline P88 evaluator summaries. NumPy only, no retrieval dependencies."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HOME = Path(__file__).resolve().parent
SOURCE = HOME.parents[1] / '.method-worktrees/photo-phase-exchange'
ARCHIVE = SOURCE / 'docs/results/one-sketch/sq_go88/out/paired.npz'
MODES = 'CLIP Z Csync Ccross Cind Zsync Zcross Zind Zquery Zphoto'.split()
BANDS = ['1_200','201_1000','1001_end']
AP = 'ap1_100 ap101_200 ap201_1000 ap1001_end'.split()
METRICS = ['ap_all','ap200','p100','hits200',*AP]
SIGNS = ['loss','tie','win']
MARGINS = 'Csync-Ccross Zsync-Zcross Csync-CLIP Zsync-Z Zind-Z Zquery-Z'.split()


def divide(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=den>0)


class Bootstrap:
    def __init__(self, labels, names):
        self.labels, self.names = labels, names
        n = len(names)
        draws = np.random.default_rng(42).multinomial(n, [1/n]*n, size=10000)
        self.weights = np.vstack([np.ones(n), draws, 1-np.eye(n)])

    def total(self, x):
        return np.bincount(self.labels, weights=x, minlength=len(self.names))

    def ratio(self, num, den):
        return divide(self.weights @ self.total(num), self.weights @ self.total(den))

    def describe(self, values):
        def valid(v):
            return float(v) if np.isfinite(v) else None
        draws = values[1:10001]
        draws = draws[np.isfinite(draws)]
        return dict(estimate=valid(values[0]), valid=int(draws.size),
                    ci95=np.quantile(draws,[.025,.975]).tolist() if draws.size else None,
                    omit_class=dict(zip(self.names,map(valid,values[10001:]))))


def exchange(z, boot):
    x, s = z['exchange'], z['stats']
    if x.shape != (len(boot.labels),2,3,3,3,3,3,3) or s.shape != x.shape[:4]+(7,):
        raise ValueError('P88 exchange/stats axes')
    if (x<0).any() or not np.isfinite(s).all():
        raise ValueError('invalid P88 counts or margins')
    np.testing.assert_array_equal(x.sum(axis=(-1,-2,-3,-4)), s[...,0])
    grid = np.indices((3,)*4).reshape(4,-1)
    masks = {}
    for view,(c,w) in {'S':grid[[0,2]], 'X':grid[[1,3]]}.items():
        for a in range(3):
            for b in range(3):
                masks[f'{view}_C{SIGNS[a]}_Z{SIGNS[b]}'] = (c==a)&(w==b)
    for j,mode in enumerate(['C','Z']):
        a,b = grid[2*j:2*j+2]
        for i in range(3):
            for k in range(3):
                masks[f'{mode}_X{SIGNS[i]}_S{SIGNS[k]}'] = (a==i)&(b==k)
    groups = {}
    for side in (0,1):
        for c in range(3):
            count = x[:,side,:,c].reshape(len(x),3,-1)
            group = f'C{SIGNS[c]}_Z{SIGNS[2*side]}'
            groups[group] = {}
            for i,band in enumerate(['all',*BANDS]):
                a = count.sum(1) if not i else count[:,i-1]
                stat = s[:,side,:,c].sum(1) if not i else s[:,side,i-1,c]
                n = stat[:,0]
                rows = dict(n=n, **{key:a[:,mask].sum(1) for key,mask in masks.items()})
                for sign in ['win','loss']:
                    key = f'C{sign}_Z{sign}'
                    rows['diff_'+sign] = rows['S_'+key]-rows['X_'+key]
                    both = masks['S_'+key]&masks['X_'+key]
                    rows['both_views_'+sign] = a[:,both].sum(1)
                rows['queries'] = n>0
                by_class = {k:boot.total(v).astype(int) for k,v in rows.items()}
                totals = {k:int(v.sum()) for k,v in by_class.items()}
                detail = {name:{k:int(v[j]) for k,v in by_class.items()}
                          for j,name in enumerate(boot.names)}
                ci = {name:boot.describe(boot.ratio(v,n))
                      for name,v in zip(MARGINS,stat[:,1:].T)}
                for j,key in enumerate(MARGINS):
                    values = divide(boot.total(stat[:,j+1]),by_class['n'])
                    for name,value in zip(boot.names,values):
                        detail[name][key] = float(value) if np.isfinite(value) else None
                for sign in ['win','loss']:
                    ratio = boot.ratio(rows['diff_'+sign],n)
                    ci['delta_joint_'+sign+'_pp'] = boot.describe(100*ratio)
                    if i==0 and side==0 and sign=='win':
                        if c==0:
                            shared = ratio
                        if c==2:
                            advantage = boot.describe(100*(shared-ratio))
                groups[group][band] = dict(counts=totals, by_class=detail, estimates=ci)
    return groups,advantage


def summarize(z):
    ids, names = z['class_ids'], z['classes'].tolist()
    if z['modes'].tolist()!=MODES or not np.array_equal(np.unique(ids),np.arange(len(names))):
        raise ValueError('modes or class labels mismatch')
    boot = Bootstrap(ids,names)
    groups, advantage = exchange(z,boot)
    metrics = {k:z[k].astype(float)*(1 if k=='hits200' else 100) for k in METRICS}

    np.testing.assert_allclose(sum(metrics[k] for k in AP), metrics['ap_all'],atol=.00012)
    np.testing.assert_allclose(z['loss'].sum((1,2))*100,100-metrics['ap_all'][:,1],atol=.00012)
    pairs, fields = z['pairs'], z['pair_fields'].tolist()
    joint,loss,tail,changes = [z[k] for k in ('joint','loss','tail','pair_changes')]
    def subset(mask):
        def mean(v): return v[mask].mean(0).tolist()
        out = dict(n=int(mask.sum()),joint=joint[mask].sum(0).tolist(),
                   loss_pp=(100*loss[mask].mean(0)).tolist(), modes={}, order_changes={})
        for j,m in enumerate(MODES):
            rows = tail[mask,j].sum(0)
            rows[3] *= 100/out['n']
            out['modes'][m] = dict(tail=rows.tolist(),**{k:mean(v[:,j]) for k,v in metrics.items()})
        for j,(a,b) in enumerate(pairs):
            d = metrics['ap_all'][mask,a]-metrics['ap_all'][mask,b]
            counts = dict(zip(fields,changes[mask,j].sum(0).tolist()))
            np.testing.assert_equal(counts['entered200']-counts['left200'],
                (metrics['hits200'][mask,a]-metrics['hits200'][mask,b]).sum())
            counts.update(sketch_up=int((d>0).sum()),sketch_down=int((d<0).sum()),
                          sketch_equal=int((d==0).sum()),ap_delta_quantiles=np.quantile(d,[0,.25,.5,.75,1]).tolist())
            out['order_changes'][MODES[a]+'-'+MODES[b]] = counts
        return out
    overall = subset(ids>=0)
    per_class = {name:subset(ids==j) for j,name in enumerate(names)}
    comparisons = {}
    for a,b in pairs:
        row = comparisons[MODES[a]+'-'+MODES[b]] = {}
        for key,v in metrics.items():
            d = v[:,a]-v[:,b]
            row[key] = boot.describe(boot.ratio(d,None))
            if key=='ap_all':
                dc = boot.total(d)
                row.update(classes_up=int((dc>0).sum()), classes_down=int((dc<0).sum()),
                           classes_equal=int((dc==0).sum()))
    main = groups['Closs_Zloss']['all']['estimates']
    harm = groups['Cwin_Zwin']['all']['estimates']['delta_joint_loss_pp']
    checks = {k:main[k] for k in MARGINS[:2]}
    checks.update(advantage_joint_win_pp=advantage, shared_delta_pp=main['delta_joint_win_pp'],
                  damage_pp=harm)
    required = [main[k] for k in MARGINS[:2]]+[advantage]
    fail = [r['ci95'][0]<=0 for r in required if r['ci95'] is not None]
    if harm['estimate'] is not None:
        fail.append(harm['estimate']>0)
    checks['reject'] = True if any(fail) else False if len(fail)==4 else None
    checks['S_above_I'] = comparisons['Zsync-Zind']['ap_all']['estimate']>0
    checks['gain_at_least_1_5'] = comparisons['Zsync-Z']['ap_all']['estimate']>=1.5
    return dict(seed=42,draws=10000,numpy=np.__version__,locked=checks,overall=overall,
                per_class=per_class,comparisons=comparisons,exchange=groups)


def run():
    if not ARCHIVE.is_file():
        sys.exit(f'Missing {ARCHIVE}')
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    path = ARCHIVE.with_name('summary.json')
    if path.exists() and json.loads(path.read_bytes())['paired_sha256']!=digest:
        raise ValueError('paired SHA-256 mismatch')
    with np.load(ARCHIVE,allow_pickle=False) as z:
        if len(z['class_ids'])!=14179 or len(z['classes'])!=25 or len(np.unique(z['sketches']))!=14179:
            raise ValueError('expected full Sketchy Ext-1')
        result = summarize(z)
    result.update(paired_sha256=digest,summary_checked=path.exists(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    text = json.dumps(result,indent=2,allow_nan=False)
    output = HOME / ('report-'+digest[:12]+'-'+result['script_sha256'][:12]+'.json')
    if not output.exists():
        with output.open('x',encoding='utf8') as f:
            f.write(text)
    elif output.read_text(encoding='utf8')!=text:
        raise ValueError('existing report differs')
    print(output)
    for name,entry in result['locked'].items():
        print(name, (entry['estimate'],entry['ci95'],entry['valid']) if isinstance(entry,dict) else entry)
    for name in ['Zsync-Z','Zsync-Zind','Zsync-Zquery','Zsync-Zphoto','Zsync-Zcross']:
        entry=result['comparisons'][name]['ap_all']
        print(name,entry['estimate'],entry['ci95'])


if __name__=='__main__':
    run()
