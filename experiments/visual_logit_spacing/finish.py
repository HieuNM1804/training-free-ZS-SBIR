"""Verify all segments against both full Kaggle archives and P115 before final analysis."""
from pull import *
import report,breadth

def final():
    if (D/'whole-vs-segments.json').exists():return offline()
    r=status();print(r['at'],[(s['pid'],s['rc'],s['saved'][-1:]) for s in r['states']],flush=True)
    if any(s['rc'] is None for s in r['states']):return False
    assert all(s['rc']==0 and s['done'] for s in r['states'])
    source=(Path(report.__file__).parent/'check_remote.py').read_text('utf8');f=D/'whole-vs-segments.json'
    if not f.exists():
        result=get('import sys\nresult=subprocess.check_output([sys.executable,"-B","-c",'+repr(source)+'],text=True)\nprint(result)');print(result)
        for a in result:
            j=a['gpu'];evidence(j,'final');assert a['sha']==read(D/'proof'/str(j)/'final/receipt.json')['paired_sha']
        f.write_text(json.dumps(dict(at=now(),source=sha(source.encode()),devices=result),indent=2))
    return offline()

def offline():
    f=D/'whole-vs-segments.json'
    source=(Path(report.__file__).parent/'check_remote.py').read_text('utf8')
    assert sha(source.encode())==read(f)['source']
    if not all(len(list((D/'segments'/str(i)).glob('*.json')))==71 for i in (0,1)):return False
    meta,z=report.load();bs=report.Bootstrap(z['class_ids'])
    for i in (0,1):
        for ptr in sorted((D.parent/'P115/segments'/str(i)).glob('*.json')):
            q=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==q['sha']
            sl=slice(2*q['start']+i,2*q['stop']+i,2)
            with np.load(file) as a:
                for k in ['ap_all','ap200','p100','hits200','ap1_100','ap101_200','ap201_1000','ap1001_end']:
                    np.testing.assert_array_equal(z[k][sl][:,:5],a[k][:,[0,1,2,6,8]])
                np.testing.assert_array_equal(z['pair_changes'][sl][:,:4],a['pair_changes'][:,[0,1,5,7]]);np.testing.assert_array_equal(z['sketches'][sl],a['sketches'])
    print('P115 exact incl Qproj P01 Psham',len(z['sketches']))
    report.paired(meta,z,bs);breadth.breadth(z,bs)
    a=100*z['ap_all'].astype(float);m=meta['modes'];p=report.read(D/'paired.json')
    stat=lambda u:bs.ci(bs.total(u))
    h=z['path_data'];assert np.max(np.abs(h[:,3:5].sum(1)-h[:,0]))<1e-8
    from partition import assess
    res,lev=assess(meta,z,bs)
    g=res['ap'];sk=lev['ap']['R'];ph=lev['ap']['photo']
    checks=dict(space=dict(positive=g['space']['ci95'][0]>0,classes=g['space']['up']>=17,
               both_edges=g['space0']['mean']>0 and g['space1']['mean']>0,negative_R=sk['space']['ci95'][1]<0),
               scale_dominant=dict(lower=g['scale_minus_space']['ci95'][0]>0),
               opposite_sides=dict(sketch=sk['full']['ci95'][1]<0,photo=ph['full']['ci95'][0]>0))
    mapping={**{i:i for i in range(9)},13:15,14:16}
    delta={}
    for i in (0,1):
        for ptr in sorted((D.parent/'P204/segments'/str(i)).glob('*.json')):
            q=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==q['sha']
            sl=slice(2*q['start']+i,2*q['stop']+i,2)
            with np.load(file) as t:
                np.testing.assert_array_equal(z['sketches'][sl],t['sketches'])
                for j,k in mapping.items():
                    for key in meta['fields'][:4]:
                        name=m[j]+'-'+key
                        d=np.abs(z[key][sl,j].astype(float)-t[key][:,k]).max()
                        delta[name]=max(delta.get(name,0.),d)
    assert len(delta)==44 and max(delta.values())==0,delta
    report.write('decision.json',dict(checks=checks,passed={key:all(v.values()) for key,v in checks.items()},
        maximum_absolute_error_P204=delta,scope='diagnostic only'))
    print(checks,delta,flush=True);return True
if __name__=='__main__':
    for _ in range(170):
        if final():break
        time.sleep(45)
