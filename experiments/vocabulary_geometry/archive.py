"""Verify the complete factorial experiment and archive its original records."""
from pathlib import Path
import hashlib,json,zipfile

def main():
    root=Path('docs/results/vocabulary-geometry-v1');root.mkdir(parents=True,exist_ok=True)
    receipt=Path('.cache/vocabulary-collection.txt').read_text(encoding='utf-8')
    expected=next(s for s in receipt.splitlines() if s.startswith('EVIDENCE ')).split()[-1]
    archive=root/'evidence.zip';assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('manifest.json'))
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
        for name in ['comparison.json','pipeline.json','source-manifest.json','constants-manifest.json','sketchy_1.json','sketchy_2.json','tuberlin.json']:
            (root/name).write_bytes(z.read('vocabulary-geometry-v1/'+name))
    report=json.loads((root/'comparison.json').read_text())
    counts={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}
    expected_cells={(601,601),(601,20000),(20000,601),(20000,20000)}
    assert len(report['results'])==3
    for run in report['results']:
        assert (run['queries'],run['gallery'])==counts[run['split']]
        assert run['full_benchmark'] and run['official_evaluator'] and run['configuration_fixed_before_evaluation']
        assert not any(run[k] for k in ['training','gradients','augmentation','gallery_input_to_method','labels_input_to_method'])
        assert run['query_batch_independent'] and run['query_order_independent']
        assert run['k']==8 and not run['softmax'] and not run['wordnet'] and run['final_residual']==0
        assert {(r['calibration_words'],r['candidate_words']) for r in run['results']}==expected_cells
        for row in run['results']:
            assert (row['map_k'],row['p_k'])==((200,200) if run['split']=='sketchy_2' else (0,100))
            print(run['split'],row['calibration_words'],row['candidate_words'],100*row['mAP'])
    (root/'status.json').write_text(json.dumps(dict(status='complete',evidence_sha256=expected,verified_entries=len(manifest),full_evaluations=12,baseline_changed=False),indent=2),encoding='utf-8')
    print('VERIFIED',len(manifest),expected)
if __name__=='__main__':main()
