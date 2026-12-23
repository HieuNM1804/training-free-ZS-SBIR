from pathlib import Path as P
import sys, subprocess, time,json,csv
r=P('docs/results/one-sketch');o=r/'sq_go08b'
for j in range(int(sys.argv[1])):
 if (o/'summary.json').exists() or (o/'failure.json').exists():break
 time.sleep(1)
if (o/'summary.json').exists():
 v=subprocess.run([sys.executable,'-X','utf8',str(r/'report.py')],capture_output=True,encoding='utf8');print(v.stderr,v.stdout[:60]);v.check_returncode()
 print(json.loads((o/'summary.json').read_bytes())['results']['CLIP']['means'])
 res=json.loads((o/'statistics.json').read_bytes())
 for b,data in res.items():
  print(b,{k:v for k,v in data.items() if k not in ('sketch_only','photo_only','style')});print([ (k,round(data[k]['ap_delta'],4)) for k in ['sketch_only','photo_only','style']]);
  rows=list(csv.DictReader((o/'class_winners.csv').open(encoding='utf-8-sig')));rows=[x for x in rows if x['baseline']==b];print([(w['category'],w['pair'],w['choice20'],round(float(w['gain_check']),3),round(float(w['gain40']),3)) for w in sorted(rows,key=lambda x:-float(x['gain_check']))[:4]+sorted(rows,key=lambda x:float(x['gain_check']))[:2]])
  fixed=list(csv.DictReader((o/'fixed.csv').open(encoding='utf-8-sig')));print([(w['pair'],*[round(float(w[k]),2) for k in ['ap_all','p100','hits200','entered200','left200']]) for w in fixed if w['baseline']==b and w['pair'] in ('short:short','shape:shape','plain:plain',data['best'][len(b)+1:])]);
else:
 print((r/'watchb.log').read_text(encoding='utf8')[:250],(r/'watchb.log').read_text(encoding='utf8')[-380:]);print([x.name for x in o.glob('*')]);sys.path.insert(0,'../../.review');import rg_bridge as b
 b.run("print(sq_proc.poll(), (sq_home/'log').read_text()[-500:]);print([(x.name,x.stat().st_size) for x in (sq_home/'out').glob('*')]);",'p8progress')
