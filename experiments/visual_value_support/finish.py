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
    delta={m[i]:stat(a[:,6]-a[:,i]) for i in range(a.shape[1]) if i!=6}
    t=p['Photo-Psham']['transitions'];tail=p['Photo-Psham']['clip_bands'][-1]
    gates=dict(ci=delta['Psham']['ci95'][0]>0,gap=delta['Psham']['mean']>=2,loo=delta['Psham']['loo'][0]>0,fix=t['fixed']>t['broken'],enter=t['entered200']>t['left200'],deep=tail['mean']>0)
    h=z['path_data']
    np.testing.assert_allclose(h[:,:3,0,0].sum(1),1-a[:,0]/100,atol=2.e-6)
    assert (h[:,:3,0,1]==0).all()
    np.testing.assert_allclose(h[:,0,11,1],h[:,0,11,0]);assert (h[:,0,12,1:3]==0).all()
    np.testing.assert_allclose(h[:,3:5].sum(1),h[:,0],atol=1.e-9)
    def diff(j,k,f=1):return bs.ci(bs.total(h[:,0,j,f]-h[:,0,k,f]),bs.total(h[:,0,0,0]))
    side=p['VP-VQ']
    H1=side['ap']['ci95'][1]<0 and side['clip_bands'][-1]['ci95'][1]<0
    early=dict(fix=diff(15,16),margin=diff(15,16,3),final=diff(6,1),relative=diff(6,5))
    H2=all(early[k]['ci95'][0]>0 for k in ['fix','margin'])
    H3=all(delta[k]['ci95'][0]>0 for k in ['FP','Parallel','Angle','Rotate','Drop'])
    mechanism=dict(H1=bool(H1),H2=bool(H2),H3=bool(H3))
    parts=[stat(100*x) for x in h[:,:5,0,0].T]
    out=dict(delta=delta,mechanism=mechanism,groups=parts,effect=early,gates={k:bool(v) for k,v in gates.items()},passed=bool(H1 and H2 and H3 and all(gates.values())))
    report.write('decision.json',out)
    print('result',a.mean(0),gates,mechanism,flush=True);return True
if __name__=='__main__':
    for _ in range(95):
        if final():break
        time.sleep(45)
