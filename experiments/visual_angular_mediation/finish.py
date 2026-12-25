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
    h=z['path_data'];y=h[:,0,0,0];summ={}
    for i in [0,1]:
        old=D.parent/'P192';hashes=read(old/'validation.json')['shards'][i]['segments']
        fs=sorted((old/'segments'/str(i)).glob('*.json'));assert len(fs)==len(hashes)==71
        for ptr,dig in zip(fs,hashes):
            q=read(ptr);f=ptr.with_suffix('.npz');assert sha(f.read_bytes())==q['sha']==dig
            sl=slice(2*q['start']+i,2*q['stop']+i,2)
            with np.load(f) as x:
                np.testing.assert_array_equal(z['sketches'][sl],x['sketches'])
                for j in [5,7,8]:
                    assert m[j]==q['modes'][j]
                    for k in meta['fields']:np.testing.assert_array_equal(z[k][sl,j],x[k][:,j])
    for i,j in [(7,9),(6,8),(7,8),(10,11),(12,13),(6,7),(9,8)]:
        A,B=[z['pair_changes'][:,meta['pairs'].index([t,5])].T for t in (i,j)]
        key=m[i]+'-'+m[j];d=h[:,0,i]-h[:,0,j]
        summ[key]=dict(ap=p[key]['ap'],deep=p[key]['clip_bands'][3],repair=stat(A[0]-B[0]),harm_saved=stat(B[1]-A[1]),exit_saved=stat(B[5]-A[5]),enter=stat(A[4]-B[4]),source=stat(100*(h[:,7,i,2]-h[:,7,j,2])),margin=bs.ci(bs.total(d[:,3]),bs.total(y)),fix=bs.ci(bs.total(100*d[:,1]),bs.total(y)))
    def ok(keys,fields):return all(summ[k][v]['ci95'][0]>0 for k in keys for v in fields)
    angles=['K-VK','KV-V'];out=dict(H1=ok(angles,['harm_saved']),H2=ok(angles,['ap','exit_saved']),H3=ok(angles,['margin','fix']),H4=ok(['Ksk-Vsk','Kph-Vph'],['ap']))
    report.write('decision.json',dict(checks=out,estimates=summ,scope='diagnostic only'))
    print(out,flush=True);return True
if __name__=='__main__':
    for _ in range(170):
        if final():break
        time.sleep(45)
