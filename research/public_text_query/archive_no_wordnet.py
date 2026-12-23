"""Verify downloaded evidence bytes and publish only local experiment records."""
from pathlib import Path
import hashlib,json,zipfile

def main():
    root=Path('docs/results/rotation-no-wordnet-full-v1');root.mkdir(parents=True,exist_ok=True)
    collection=Path('.cache/no-wordnet-collection.txt').read_text(encoding='utf-8')
    line=next(s for s in collection.splitlines() if s.startswith('EVIDENCE '))
    expected=line.split()[-1];archive=root/'evidence.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('evidence-manifest.json'))
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
        prefix='rotation-no-wordnet-full-v1/'
        report=json.loads(z.read(prefix+'comparison.json'))
        for name in ['comparison.json','construction.json','sketchy_1.json','sketchy_2.json','tuberlin.json','pipeline.json','source-manifest.json','revision.json']:
            (root/name).write_bytes(z.read(prefix+name))
    counts={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}
    for run in report['results']:
        assert (run['queries'],run['gallery'])==counts[run['split']]
        assert run['full_benchmark'] and run['control_metrics_exact']
        build=run['construction']
        assert build['vocabulary_size']==601 and not build['wordnet_used']
        assert build['all_geometry_recomputed_from_base_vocabulary']
        assert not build['hyperparameters_retuned'] and build['posterior_k']==32
        assert not run['training'] and not run['gradient']
        assert not run['gallery_input_to_method'] and not run['labels_input_to_method']
        assert {r['residual'] for r in run['results']}=={0.0,0.1}
        for row in run['results']:
            assert abs(row['mAP']-row['control_mAP']-row['delta_mAP'])<1e-12
            print(run['split'],'residual',row['residual'],'mAP',round(100*row['mAP'],4),'control',round(100*row['control_mAP'],4),'delta_pp',round(100*row['delta_mAP'],4))
    status=dict(status='complete',full_benchmark=True,evidence_sha256=expected,
        verified_archive_entries=len(manifest),wordnet_used=False,
        benchmark_exposure='exploratory, previously observed test benchmarks',
        published_sota_reproduction=None,comparison='comparison.json')
    (root/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print('VERIFIED',len(manifest),expected)

if __name__=='__main__':main()
