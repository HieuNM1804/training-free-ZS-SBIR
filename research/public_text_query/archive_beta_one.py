from pathlib import Path
import csv,hashlib,json,zipfile
root=Path('docs/results/beta-one-k-search-v1');root.mkdir(parents=True,exist_ok=True)
collection=Path('.cache/beta-one-collection.txt').read_text(encoding='utf-8')
expected=next(s for s in collection.splitlines() if s.startswith('EVIDENCE ')).split()[-1]
archive=root/'evidence.zip';assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
with zipfile.ZipFile(archive) as z:
 manifest=json.loads(z.read('evidence-manifest.json'))
 assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
 prefix='beta-one-k-search-v1/'
 for name in z.namelist():
  if name.startswith(prefix) and '/' not in name[len(prefix):]:
   dest=root/name[len(prefix):]
   if dest.suffix in ['.json','.csv']:dest.write_bytes(z.read(name))
report=json.loads((root/'comparison.json').read_text(encoding='utf-8'))
assert report['beta']==1 and not report['strict_zero_shot']
assert len(report['results'])==3
counts={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}
for run in report['results']:
 assert (run['queries'],run['gallery'])==counts[run['split']]
 assert run['full_benchmark'] and not run['training'] and not run['gradient']
 assert not run['gallery_input_to_method'] and not run['labels_input_to_method']
 assert sorted(r['k'] for r in run['search_rows'])==[2,4,8,16,32,64,128]
 assert run['vocabulary_size']==601 and not run['wordnet_used']
 assert run['sketch_residual_weight']==0 and run['unseen_labels_used_for_selection']
 best=min(run['exact_candidates'],key=lambda r:(-r['mAP'],-r['precision'],r['k']))
 assert best==run['best'] and best['beta']==1 and best['original_evaluator']
 print(run['split'],'best_k',best['k'],'mAP_percent',100*best['mAP'],'precision_percent',100*best['precision'])
status=dict(status='complete',full_benchmark=True,evidence_sha256=expected,verified_files=len(manifest),beta=1,strict_zero_shot=False,comparison='comparison.json',active_configuration_changed=False)
(root/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
print('VERIFIED',len(manifest),expected)
