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
    res=assess(meta,z,bs);ap=res['ap']
    cert=z['cert'];assert cert.shape==(14179,9)
    np.testing.assert_allclose(cert[:,0],1-a[:,8]/100,atol=1e-6)
    assert (cert>=0).all() and (cert[:,2]<=cert[:,1]+1e-10).all() and (cert[:,1]<=cert[:,0]+1e-10).all()
    assert cert[:,8].max()<1e-5
    names=['loss','unchangeable_loss','irreducible_estimate','ambiguous','certified_sample','kd_direction_drift','distinct','ties','numeric_error']
    stats={name:stat(cert[:,i]*(1 if i in [6,8]else 100))for i,name in enumerate(names)}
    v=stats['irreducible_estimate'];k=int((np.bincount(bs.y,weights=cert[:,2])/bs.weight>.02).sum())
    checks=dict(certificate=dict(positive=v['ci95'][0]>2,classes=k>=17))
    for i in (0,1):
        parts=sorted((D.parent/'P206/segments'/str(i)).glob('*.json'));assert len(parts)==71
        for ptr in parts:
            q=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==q['sha']
            sl=slice(2*q['start']+i,2*q['stop']+i,2)
            with np.load(file)as t:
                for key in t.files:
                    if key!='latency_s':np.testing.assert_array_equal(z[key][sl],t[key])
    report.write('certificate.json',dict(stats=stats,classes=k,maxabs=cert[:,8].max(),sample=64))
    mapping={**{i:i for i in range(7)},7:19,8:18}
    delta={}
    assert all(m[j]==read(D.parent/'P203/segments/0/00100.json')['modes'][k] for j,k in mapping.items())
    for i in (0,1):
        for ptr in sorted((D.parent/'P203/segments'/str(i)).glob('*.json')):
            q=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==q['sha']
            sl=slice(2*q['start']+i,2*q['stop']+i,2)
            with np.load(file) as t:
                np.testing.assert_array_equal(z['sketches'][sl],t['sketches'])
                for j,k in mapping.items():
                    for key in meta['fields'][:4]:
                        name=m[j]+'-'+key
                        d=np.abs(z[key][sl,j].astype(float)-t[key][:,k]).max()
                        delta[name]=max(delta.get(name,0.),d)
    assert len(delta)==36 and max(delta.values())==0,delta
    report.write('decision.json',dict(checks=checks,passed={key:all(v.values()) for key,v in checks.items()},
        maximum_absolute_error_P203=delta,scope='diagnostic only'))
    print(checks,delta,flush=True);return True
if __name__=='__main__':
    for _ in range(170):
        if final():break
        time.sleep(45)
