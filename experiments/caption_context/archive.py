"""Check completed remote evidence before adding it to the research ledger."""
from pathlib import Path
import hashlib,json,zipfile
OUT=Path('docs/results/caption-context-v1')


def write(path,value):
    path.write_bytes((json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode())


def verify():
    expected=(OUT/'evidence.zip.sha256').read_text().strip()
    assert hashlib.sha256((OUT/'evidence.zip').read_bytes()).hexdigest()==expected
    reports=[]
    with zipfile.ZipFile(OUT/'evidence.zip') as z:
        manifest=json.loads(z.read('manifest.json'))
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
        assert json.loads(z.read('caption-context-v1/pipeline.json'))['phase']=='complete'
        build=json.loads(z.read('caption-context-v1/construction.json'))
        assert build['caption_count']==100000 and build['vocabulary']==601
        assert max(build['bank_reconstruction'].values())<1e-6
        assert build['corpus']['captions_sha256']=='a8fa68837271d85f746455ff1830ac63f09f3b6368fb3c52280b251eb0da3d9c'
        for split in ['sketchy_1','sketchy_2','tuberlin']:
            r=json.loads(z.read('caption-context-v1/'+split+'.json'))
            assert r['queries']==1024 and r['inductive'] and not r['full_benchmark']
            assert r['native_reconstruction_error']<1e-6
            assert [x['condition'] for x in r['results']]==['native','caption_filtered','caption_top1_text']
            reports.append(r);write(OUT/(split+'.json'),r)
        write(OUT/'manifest.json',manifest);write(OUT/'construction.json',build)
    record=dict(id='caption-context-v1',evaluation_scope='diagnostic',description='Single fixed public caption corpus filters original601 concept candidates without target names, score fusion or embedding averaging.',evidence_directory=str(OUT).replace('\\','/'),evidence_sha256=expected,results_by_split=reports)
    write(OUT/'summary.json',record)
    print('VERIFIED',expected,[(r['split'],[(x['condition'],x['mAP']) for x in r['results']]) for r in reports])


if __name__=='__main__':verify()
