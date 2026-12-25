"""Verify all segments against both full Kaggle archives and P158 before final analysis."""
from pull import *
import report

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
        for ptr in sorted((D.parent/'P158/segments'/str(i)).glob('*.json')):
            q=read(ptr);f=ptr.with_suffix('.npz');assert sha(f.read_bytes())==q['sha']
            sl=slice(2*q['start']+i,2*q['stop']+i,2)
            with np.load(f) as a:
                for k in a.files:
                    if k not in ('path_data','latency_s'):np.testing.assert_array_equal(z[k][sl],a[k])
    report.paired(meta,z,bs)
    a=z['path_data'];assert a.shape==(14179,2,3,20)
    np.testing.assert_allclose(a[:,:,:,:2].sum((2,3)),np.repeat(1.-z['ap_all'][:,4:5],2,axis=1),atol=2e-6)
    from ratios import stats
    report.write('decision.json',stats(a,bs));return True
if __name__=='__main__':
    for _ in range(105):
        try:
            if final():break
        except (RuntimeError,TimeoutError) as e:print(now(),str(e)[:140],flush=True)
        time.sleep(45)
