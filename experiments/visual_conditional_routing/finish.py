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
    assert m[6]=='Key' and m[9]=='Null' and m[10]=='Angle'
    rates={};shared=bs.total(h[:,3,0,0]);assert shared.min()>0
    for i in [1,4,5,7,8,9,10,13]:
        rates[m[i]]=bs.ci(bs.total(100*(h[:,3,6,1]-h[:,3,i,1])),shared)
    def passes(k):
        q=p['Key-'+k]['ap']
        return q['mean']>=2 and q['ci95'][0]>0 and q['loo'][0]>0 and q['up']>=13
    checks=dict(gain=all(passes(k)for k in ['FP','Psham']),
        mechanism=all(p['Key-'+k]['ap']['ci95'][0]>0 for k in ['Replay','Null','Angle','Value','Both','Self']),
        transfer=all(rates[k]['ci95'][0]>0 for k in ['Null','Angle']),
        top=p['Key-Psham']['hits']['mean']>0)
    report.write('decision.json',dict(checks=checks,all_pass=all(checks.values()),other_positive_repair=rates,
        sides={k:p[k+'-FP']for k in ['Photo','Sketch']},candidate=p['Key-Psham'],scope='development only'))
    print(checks,flush=True);return True
if __name__=='__main__':
    for _ in range(170):
        if final():break
        time.sleep(45)
