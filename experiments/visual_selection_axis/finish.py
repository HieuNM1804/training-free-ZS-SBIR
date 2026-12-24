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
    stats=read(D/'paired.json');x=z['path_data'][:,3:6,6,10].astype(float)*100
    delta=(z['ap_all'][:,6].astype(float)-z['ap_all'][:,1])*100
    np.testing.assert_allclose(x.sum(1),delta,atol=.0001,rtol=0)
    bands=[bs.ci(bs.total(v)) for v in x.T];ref=stats['Both-FP']['transitions'];q=stats['Both-Psham']['ap']
    gates=dict(gap=q['mean']>=2,ci=all(stats['Both-'+j]['ap']['ci95'][0]>0 for j in meta['modes'] if j!='Both'),fixed=ref['fixed']>ref['broken'],entered=ref['entered200']>ref['left200'],tail=bands[2]['mean']>0)
    report.write('decision.json',dict(gates=gates,passed=bool(all(gates.values())),fp_bands=bands))
    print('gates',gates,'strong',q,'vsFP',stats['Both-FP']['ap'],ref,flush=True)
    print('mAP',z['ap_all'].mean(0,dtype=float)*100)
    return True
if __name__=='__main__':
    for j in range(55):
        if final():break
        time.sleep(43)
