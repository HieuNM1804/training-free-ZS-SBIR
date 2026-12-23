"""Make the 25-class audit directly inspectable from downloaded class totals."""
import json
from .role_b1ledger_report import np,d,p,ledger,read,sha
from .role_b1ledger_b_report import check
from .role_b1strong_report import strong


def render():
    f = np.load(d/'role_b1risk_w.npz')
    b = np.load(d/'role_b1risk.npz')
    data = {'W₀':{'W₀':f['totals']},'B1':{'B1':b['totals']}}
    paths = ['role_b1risk_w','role_b1ledger','role_b1ledger_ctrl']
    paths += ['role_b1risk','role_b1ledger_b','role_b1ledger_b_ctrl']
    paths += ['role_b1strong','role_b1strong_w']
    data['B1']['B1 × W₀'] = strong(0,b)['totals']
    data['W₀']['B1 × W₀'] = strong(1,f)['totals']
    for j in (0,1):
        for key,r in [('W₀',read(j,f)),('B1',check(j,b))]:
            for tag,a in zip(r['tags'],r['totals']):
                data[key][str(tag).replace('W0','W₀')] = a
    names = json.loads((d.parent/'ext1-visual-error-audit/results/zero.json').read_bytes())['classes']
    assert len(names)==25 and names==sorted(names)
    n = np.bincount(f['g'][f['src']])
    anchor = np.load(d/'role_metricshift.npz')
    results = {}
    for key,methods in data.items():
        results[key] = {}
        for name in ['B1','W₀','B1 × W₀','U','h','z']:
            vals = ledger(methods[name])
            ix = list(anchor['tags']).index('product' if name=='B1 × W₀' else name.replace('₀','0'))
            np.testing.assert_allclose((vals.sum(1)+anchor['sums'][ix,:,0])/n,1,atol=1.e-6,rtol=0)
            results[key][name] = (100*np.vstack([vals.sum(0)/n.sum(),vals/n[:,None]])).round(8).tolist()
    coverage = d/'role_b1coverage.json'
    lookup = json.loads(coverage.read_bytes())['indices']
    ids = np.array([lookup[k.replace('_',' ')] for k in names])
    groups = [(ids>=0)&(ids<601),ids>=601,ids<0]
    assert [int(g.sum()) for g in groups]==[18,6,1]
    for systems in results.values():
        for rows in systems.values():
            per = np.array(rows[1:])
            for mask in groups:
                rows.append(np.average(per[mask],axis=0,weights=n[mask]).round(8).tolist())
    hashes = {k:sha(d/(k+'.npz')) for k in paths}
    hashes['coverage'] = sha(coverage)
    values = dict(names=names,q=n.tolist(),cost=results,hashes=hashes,
                  groups=[g.tolist() for g in groups],sizes=[int(n[g].sum()) for g in groups])
    template = p.with_name('role_b1plot.html').read_text(encoding='utf8')
    return template.replace('@@DATA@@',json.dumps(values,ensure_ascii=False,separators=(',',':')))


if __name__=='__main__':
    out = d/'role_b1plot.html'
    out.write_bytes(render().encode('utf8'))
    print(out.name,sha(out))
