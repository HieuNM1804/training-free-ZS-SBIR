import sys,time,subprocess as sp
from pathlib import Path as P
sys.path[:0]=['../../../.review','.'];from kernel import SketchKernel
for _ in range(22):
 try:
  with SketchKernel() as k:
   res=k.run('''p=Path('/kaggle/working/ph1074a');print([(x.name,len(list((x/'proof').glob('*-exit.json'))),len(list(x.glob('*.npz'))))for x in p.glob('split?')]);print([x.read_text()[-640:]for x in p.glob('log?')]);print([x.read_text()[-650:]for x in p.glob('split?/**/*.stderr')if x.stat().st_size][-2:]);print(sp.getoutput('nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv'));print('done',len(list(p.glob('split?/done.json'))))''')
  print(res,flush=True)
  if 'Error:' in res or 'Traceback' in res or 'Tesla' not in res:break
  if 'done 2' in res:
   for args in [['fetch.py','ph1074a'],['report.py','ph1074a'],['rank_check.py']]:
    rc=sp.run([sys.executable,'-B',*args],capture_output=True);print(rc.stdout.decode()[:1250] if args[0]!='rank_check.py' else rc.stdout.decode()[:150],rc.stderr.decode()[-650:],flush=True)
    if rc.returncode:break
   break
 except Exception as ex:print(str(ex)[:320],flush=True)
 time.sleep(40)
