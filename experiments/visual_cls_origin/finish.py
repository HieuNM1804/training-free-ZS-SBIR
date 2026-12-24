"""Verify all segments against both full Kaggle archives and P110 before final analysis."""
from pull import *
import report,breadth,mediation

def final():
    r=status();print(r['at'],[(s['pid'],s['rc'],s['saved'][-1:]) for s in r['states']],flush=True)
    if any(s['rc'] is None for s in r['states']):return False
    assert all(s['rc']==0 and s['done'] for s in r['states'])
    source=(Path(report.__file__).parent/'check_remote.py').read_text('utf8');f=D/'whole-vs-segments.json'
    if not f.exists():
        result=get('import sys\nresult=subprocess.check_output([sys.executable,"-B","-c",'+repr(source)+'],text=True)\nprint(result)');print(result)
        for a in result:
            j=a['gpu'];evidence(j,'final');assert a['sha']==read(D/'proof'/str(j)/'final/receipt.json')['paired_sha']
        f.write_text(json.dumps(dict(at=now(),source=sha(source.encode()),devices=result),indent=2))
    assert sha(source.encode())==read(f)['source']
    if not all(len(list((D/'segments'/str(i)).glob('*.json')))==71 for i in (0,1)):return False
    meta,z=report.load();bs=report.Bootstrap(z['class_ids'])
    for i in (0,1):
        for ptr in sorted((D.parent/'P110/segments'/str(i)).glob('*.json')):
            q=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==q['sha']
            sl=slice(2*q['start']+i,2*q['stop']+i,2)
            with np.load(file) as a:
                for k in ['ap_all','ap200','p100','hits200','ap1_100','ap101_200','ap201_1000','ap1001_end']:
                    np.testing.assert_array_equal(z[k][sl,:5],a[k][:,[0,1,14,15,6]])
                np.testing.assert_array_equal(z['pair_changes'][sl,:4],a['pair_changes'][:,[0,13,14,5]]);np.testing.assert_array_equal(z['sketches'][sl],a['sketches'])
    print('P110 exact incl Qproj Pproj Both',len(z['sketches']))
    report.paired(meta,z,bs);report.neighbor_effects(z,bs);breadth.breadth(z,bs)
    results=mediation.mediation(z,bs)
    print('mAP',z['ap_all'].mean(0,dtype=float)*100)
    for k in ['ap','pair_pp','margin','std_margin']:
        print(k,[(a,round(results[k][a]['mean'],6)) for a in ('A_minus_D','A_minus_sham','QA','QA_minus_Qproj','Qproj','QD')])
    return True
if __name__=='__main__':
    for j in range(55):
        if final():break
        time.sleep(43)
