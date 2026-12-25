"""P195. Verify origin and overlap, then recompute from two distinct receipts."""
from pull import *
sys.path.insert(1,str(Path(__file__).resolve().parent.parent))
import report,breadth
O=D.parent/'P195'
def files(d):
    with tarfile.open(d/'visual.tgz') as z:return {k:z.extractfile(k).read() for k in z.getnames()}
def verify_code():
    a,b=files(O),files(D)
    assert read(O/'launch.json')['sha']==sha((O/'visual.tgz').read_bytes())=='4b73da07be8a253e6081a89e0e5b4a710d538fb8ae78314181582c5a05a24061'
    target='image/experiments/one_sketch/evaluate.py'
    assert a.keys()==b.keys() and {k for k in a if a[k]!=b[k]}=={target,'image/lock92.json'}
    assert b[target].count(b'[6800:]')==2 and b[target].replace(b'[6800:]',b'')==a[target]
    for m in [a,b]:
        for k,h in json.loads(m['image/lock92.json']).items():assert sha(m['image/'+k].replace(b'\r\n',b'\n'))==h
    return a,b

def load():
    old,new=verify_code();meta=read(O/'segments/0/00100.json');ref=read(D/'whole-vs-segments.json')
    z={};seen=np.zeros(len(IDS),np.int32);evidence=[]
    for dev in range(2):
        ids=IDS[dev::2]
        for folder,stage,cdata,q,stops,offset in [(O,'partial',old,ids,range(100,6901,100),0),(D,'failure',new,ids[6800:],[100,200,len(ids)-6800],6800)]:
            d=folder/'proof'/str(dev)/stage;f=d/'image/full';rec=read(d/'receipt.json')
            assert sha((d/'evidence.zip').read_bytes())==rec['zip_sha']
            with zipfile.ZipFile(d/'evidence.zip') as archive:
                assert archive.testzip() is None and all((d/k).read_bytes()==archive.read(k) for k in archive.namelist())
            run=read(f/'run.json');aud=read(f/'audit.json');digest=sha('\n'.join(q).encode())
            assert run['shard']==dev and run['queries']==len(q) and run['seed']==42 and run['query_ids_sha256']==digest
            assert all(sha(cdata['image/'+k])==h for k,h in run['code_sha256'].items())
            assert aud['rejected_two'] and all(v['passed'] and v['max_abs']==0 for v in aud['modes'].values())
            if offset:
                err=read(f/'failure.json')['traceback']
                assert 'summary.json' in err and 'Out of range float values are not JSON compliant: nan' in err
                assert rec['paired_sha']==ref['devices'][dev]['sha']
                assert ref['devices'][dev]['n']==len(q)
            probes=sorted((d/'image/probe').glob('*-[0-9].json'));assert len(probes)==9
            drift=[]
            for file in probes:
                for mode,v in read(file)['checks'].items():
                    assert v['passed'] and v['aligned']['exact'] and v['max_abs']==0
                    if not v['native']['exact']:drift.append(dict(mode=mode,case=file.stem,**v['native']))
            evidence.append(dict(bundle=sha((folder/'visual.tgz').read_bytes()),shard=dev,offset=offset,zip_sha=rec['zip_sha'],drift=drift,versions=run['versions']))
            for n in stops:
                file=folder/'segments'/str(dev)/f'{n:05d}.npz';r=read(file.with_suffix('.json'))
                assert all(r[k]==meta[k] for k in ['fields','classes','pairs','pair_fields','modes'])
                assert sha(file.read_bytes())==r['sha'] and r['stop']==n and r['start']==((n-1)//100)*100
                assert r['query_sha']==digest and r['gallery_sha']==GALLERY and r['lock_sha']==sha(cdata['image/lock92.json'])
                assert all(sha((f/(t+'.json')).read_bytes())==r[t+'_sha'] for t in ('run','audit'))
                sl=(np.arange(r['start'],n)+offset)*2+dev;overlap=offset and n==100
                assert (seen[sl]==int(bool(overlap))).all();seen[sl]+=1
                with np.load(file) as a:
                    assert not z or set(z)==set(a.files)
                    np.testing.assert_array_equal(a['sketches'],IDS[sl])
                    for k in a.files:
                        b=a[k];assert k=='sketches' or np.isfinite(b).all()
                        if k not in z:z[k]=np.empty((len(IDS),*b.shape[1:]),IDS.dtype if k=='sketches' else b.dtype)
                        if overlap:
                            if k!='latency_s':np.testing.assert_array_equal(z[k][sl],b,err_msg=k)
                        else:z[k][sl]=b
    assert np.all(seen==1+((np.arange(len(IDS))>=13600)&(np.arange(len(IDS))<13800)))
    report.write('validation.json',dict(N=len(IDS),shared=200,checked=sorted(set(z)-{'latency_s'}),shards=evidence))
    return meta,z

def final():
    if (D/'whole-vs-segments.json').exists():return offline()
    r=status();print(r['at'],[(s['pid'],s['rc'],s['saved'][-1:]) for s in r['states']],flush=True)
    if any(s['rc'] is None for s in r['states']):return False
    assert all(s['rc']==1 and s['done'] and len(s['saved'])==3 for s in r['states'])
    source=(Path(__file__).parent/'check_remote.py').read_text('utf8');f=D/'whole-vs-segments.json'
    if not f.exists():
        result=get('import sys\nresult=subprocess.check_output([sys.executable,"-B","-c",'+repr(source)+'],text=True)\nprint(result)');print(result)
        for a in result:
            j=a['gpu'];assert a['sha']==read(D/'proof'/str(j)/'failure/receipt.json')['paired_sha']
        f.write_text(json.dumps(dict(at=now(),source=sha(source.encode()),devices=result),indent=2))
    return offline()

def offline():
    f=D/'whole-vs-segments.json'
    source=(Path(__file__).parent/'check_remote.py').read_text('utf8')
    assert sha(source.encode())==read(f)['source']
    if not all(len(list((D/'segments'/str(i)).glob('*.json')))==3 for i in (0,1)):return False
    meta,z=load();bs=report.Bootstrap(z['class_ids'])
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
    f=D.parent/'P184/group.npy';assert sha(f.read_bytes())=='91656b46c8e355f60401ec6792eb060b0ca2f51de591df45c6b21289d70aa5d0'
    low=np.load(f);assert low.sum()==2291 and (a[low,4]<50).all()
    stats={}
    for group,sub in [('hard',low),('other',~low),('all',np.ones_like(low))]:
        row={};stats[group]=row
        def ci(v,d=1.):return bs.ci(bs.total(v*sub),bs.total(d*sub))
        def metrics(i,j=None):
            def diff(x):return x[:,i] if j is None else x[:,i]-x[:,j]
            return dict(ap=ci(diff(a)),source=ci(100*diff(h[:,7,:,2])),other_ap=ci(100*diff(h[:,7,:,5])),fix=ci(100*diff(h[:,3,:,1]),h[:,3,0,0]),hits=ci(diff(z['hits200'].astype(float))),margin=ci(diff(h[:,7,:,4])))
        for i in range(len(m)):row[m[i]]=metrics(i)
        for i,j in [(6,5),(6,13),(6,11),(6,7),(6,9),(5,12),(9,8),(11,10),(6,4)]:row[m[i]+'-'+m[j]]=metrics(i,j)
    def good(names,fields,group='hard'):
        return all(stats[group]['U9-'+k][v]['ci95'][0]>0 for k in names for v in fields)
    ctrl=['A9','Uperm'];y=['other_ap','fix']
    out=dict(H1=good(ctrl,['source']),H2=good(ctrl,y),H3=good(['U11'],y),H4=good(['Uperm'],['ap','hits'],'all'))
    report.write('decision.json',dict(checks=out,estimates=stats,scope='diagnostic only'))
    print(out,flush=True);return True
if __name__=='__main__':
    for _ in range(170):
        if final():break
        time.sleep(45)
