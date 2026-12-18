"""Check the frozen transfer and compare aggregate scores only."""
from pathlib import Path
import hashlib,json,numpy as np
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'docs/results';OUT=D/'z-transfer';P=Path(__file__).parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def report():
    lf=P/'lock.json';lock=json.loads(lf.read_bytes())
    assert sha(lf)=='0e94885af771babd3f7d88bc2014ee0d306048853436d805cca0f425fae2ae5f'
    for f,h in lock['files'].items():assert sha(ROOT/f)==h,f
    for src,expect in [(OUT/'sketchy_2.json','dddbd4a88bc1c99cee569b7c51db17ca7b3187f7b9f8ad7279b2198f1d494605'),
                       (OUT/'tuberlin.json','ad8a9ca20e48548fcc81abd720cc60171630ade3fb672bb8e387e69da27a71b2'),
                       (D/'ext1-pair-replay/role_rgb_api.npz','9df7414c1989afad9bf3d3b6605a663ac819a6027bc483e8e49c63da32a07751')]:
        assert sha(src)==expect,src
    rows=[]
    print('split q g | z mAP P | B1 B1xW0 seen | deltas')
    for sp in ('sketchy_1','sketchy_2','tuberlin'):
        ref=json.loads((D/'fixed-prefix-routing/results'/('compare-'+sp+'.json')).read_bytes())
        assert ref['split']==sp
        if sp=='sketchy_1':
            a=np.load(D/'ext1-pair-replay/role_rgb_api.npz')
            assert a['api']==sha(P.parent/'ext1_pair_replay/rgb_inference.py') and a['rd']==sha(P.parent/'ext1_pair_replay/refine_descriptor.py')
            assert a['ck']==lock['checkpoint'] and a['x'].shape==(2,ref['queries'],2)
            m,p=a['x'][1].mean(axis=0)*100
        else:
            r=json.loads((OUT/(sp+'.json')).read_bytes())
            assert r['lock']==sha(lf) and r['checkpoint']==lock['checkpoint'] and r['code']==sha(P/'transfer.py')
            assert r['split']==sp and r['queries']==ref['queries'] and r['gallery']==ref['photos']
            assert r['coverage']==lock['coverage'][sp]==ref['coverage']
            assert [r['map_k'],r['p_k']]==lock['cutoffs'][sp] and r['max_error']<1e-6
            m,p=100*r['mAP'],100*r['precision']
        assert 0<=m<=100 and 0<=p<=100
        base=np.array([ref['results'][k]['ap_p'][0] for k in ('b1','product','full')]);row=np.r_[m,p,base,m-base];rows.append(row)
        print(sp,ref['queries'],ref['photos'],row.round(5))
    print('mean mAP, baselines and deltas',np.delete(np.mean(rows,axis=0),1).round(5))
if __name__=='__main__':report()
