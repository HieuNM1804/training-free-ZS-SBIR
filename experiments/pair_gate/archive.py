"""Validate completed pair-gate evidence without running local model analysis."""
from pathlib import Path
import hashlib,json,zipfile
OUT=Path('docs/results/pair-gate-v1')


def write(path,value):
    path.write_bytes((json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode())


def verify():
    archive=OUT/'evidence.zip'
    expected=(OUT/'evidence.zip.sha256').read_text().strip()
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
    reports=[]
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('manifest.json'))
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
        assert json.loads(z.read('pair-gate-v1/pipeline.json'))['phase']=='complete'
        for split in ['sketchy_1','sketchy_2','tuberlin']:
            r=json.loads(z.read('pair-gate-v1/'+split+'.json'))
            audit=json.loads(z.read('pair-gate-v1/'+split+'-numerical-audit.json'))
            assert r['queries']==1024 and not r['full_benchmark'] and r['inductive']
            assert r['official_metric_adapter_exact'] and r['photo_cache_error']<1e-5
            assert r['chunk_error']<2e-5 and max(audit['errors'].values())<2e-5
            assert [v['condition'] for v in r['results']]==['native_posterior','candidate_gate','white_gate']
            reports.append(r)
            write(OUT/(split+'.json'),r);write(OUT/(split+'-numerical-audit.json'),audit)
        write(OUT/'manifest.json',manifest)
    result=dict(id='pair-gate-v1',evaluation_scope='diagnostic',
        description='Inductive candidate-specific final QuickGELU gates with fixed native public text synthesis and RGB cosine scoring.',
        evidence_directory=str(OUT).replace('\\','/'),evidence_sha256=expected,
        results_by_split=reports)
    write(OUT/'summary.json',result)
    print('VERIFIED',expected,[(r['split'],r['results'][1]['mAP'],r['results'][1]['delta_native']) for r in reports])
    return result


if __name__=='__main__':verify()
