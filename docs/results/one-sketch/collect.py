from pathlib import Path as P
import sys,runpy,io,contextlib,json
sys.path[:0]=['.','../../.review'];import kaggle_resume as kr
r=P('docs/results/one-sketch');a=r/'sq_go06';b=r/'sq_go06r'
for folder,replay in [(a,False),(b,True)]:
 if not (folder/'summary.json').exists():
  if replay:
   status=kr.collect(kr.submit("print(sq_rthread.is_alive(),'sq_rproc' in globals())",'replay_thread'),wait=15);print('pending,started',status)
   if 'True' not in status.split()[-1]:break
  script=P('../../.review/sq_check.py').read_text()
  if replay:script=script.replace('sq_home','sq_rhome').replace('sq_proc','sq_rproc')
  exec(script,{})
 if (folder/'failure.json').exists():print((folder/'failure.json').read_text()[-800:]);break
 if not (folder/'summary.json').exists():break
 if not replay and not (a/'contrasts.json').exists():
  with contextlib.redirect_stdout(io.StringIO()):runpy.run_module('experiments.one_sketch.report',run_name='__main__')
  print((a/'contrasts.json').read_text())
 if replay:runpy.run_path(str(r/'replay/verify.py'))
