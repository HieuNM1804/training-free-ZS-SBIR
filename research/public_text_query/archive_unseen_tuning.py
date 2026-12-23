"""Verify archived full-search evidence and label unseen selection explicitly."""
from pathlib import Path
import csv,hashlib,json,zipfile

def main():
    root=Path('docs/results/unseen-tuning-601-v3');root.mkdir(parents=True,exist_ok=True)
    text=Path('.cache/unseen-tuning-collection.txt').read_text(encoding='utf-8')
    expected=next(line for line in text.splitlines() if line.startswith('EVIDENCE ')).split()[-1]
    archive=root/'evidence.zip';assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('evidence-manifest.json'))
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
        prefix='unseen-tuning-601-v3/'
        for name in z.namelist():
            if name.startswith(prefix) and '/' not in name[len(prefix):]:
                target=root/name[len(prefix):]
                if target.suffix in ['.json','.csv','.png','.pdf']:target.write_bytes(z.read(name))
    report=json.loads((root/'comparison.json').read_text(encoding='utf-8'))
    assert report['selection_uses_unseen_labels'] and not report['strict_zero_shot']
    assert len(report['results'])==3
    counts={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}
    for row in report['results']:
        assert (row['queries'],row['gallery'])==counts[row['split']]
        assert row['full_benchmark'] and row['official_replay_exact'] and row['original_evaluator']
        assert row['k'] in [2,4,8,16,32,64,128]
        assert row['unseen_labels_used_for_selection'] and not row['strict_zero_shot']
        assert not row['training'] and not row['gradient']
        assert not row['gallery_input_to_method'] and not row['labels_input_to_method']
        assert row['sketch_residual_weight']==0 and not row['wordnet_used']
        print(row['split'],'k',row['k'],'beta',row['beta'],'mAP',100*row['mAP'],'precision',100*row['precision'])
    status=dict(status='complete',full_benchmark=True,evidence_sha256=expected,
        verified_archive_entries=len(manifest),vocabulary_size=601,wordnet_used=False,
        unseen_labels_used_for_selection=True,strict_zero_shot=False,training=False,
        published_sota_reproduction=None,comparison='comparison.json')
    (root/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print('VERIFIED',len(manifest),expected)

if __name__=='__main__':main()
