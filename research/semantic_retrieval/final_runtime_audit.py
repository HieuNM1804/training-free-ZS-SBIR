from pathlib import Path
import json,hashlib,psutil
P=Path('/kaggle/working/clip-rank')
for name in ['text-context-consensus','text-concept-map']:
 O=P/name;assert (O/'complete.json').exists();v=json.loads((O/'verification.json').read_text())
 assert v['parameter_hash']=='0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0'
 for f,h in v['source_hashes'].items():assert hashlib.sha256((O/f).read_bytes()).hexdigest()==h,(name,f)
 assert hashlib.sha256((O/'banks.pt').read_bytes()).hexdigest()==v['banks_sha256']
 print('RELEASE_VERIFIED',name,'source_and_banks_unchanged',list(v['reports']))
active=[]
for p in psutil.process_iter(['cmdline','status']):
 if p.info['status']!='zombie' and any('/clip-rank/' in s and s.endswith('.py') for s in (p.info['cmdline'] or [])):active.append({'pid':p.pid,'cmd':p.info['cmdline']})
print('ACTIVE_RESEARCH_WORKERS',json.dumps(active))
assert not active
