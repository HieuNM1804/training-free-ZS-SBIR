from review import *
for j in range(110):
 for k in (0,1):
  d=R/str(k)
  if (d/'done.json').exists() and not (d/'link.json').exists():
   z=study(k);a=paired(k);l=link(k);print(k,z['n'],a['prompts'],l['empty'],flush=True)
  dst=R/'linear'/str(k)
  if (dst/'done.json').exists() and (d/'link.json').exists() and not (dst/'summary.json').exists():
   print('S',k,analyse(k)['DLS'],flush=True)
 if all((R/str(k)/'link.json').exists()for k in range(2)):
  if not (R/'shared.json').exists():print(cross()['all'],flush=True)
  if not all((R/str(k)/'inspection.json').exists()for k in (0,1)):
   subprocess.run([sys.executable,'-Bu','-X','utf8',str(C/'choose.py')],check=True)
  if all((R/'linear'/str(k)/'summary.json').exists() for k in (0,1)):
   from report import compile_html
   compile_html();print('Ready');break
 if j%3==0:print(time.ctime(),[len(list((d/str(k)).glob('[0-9]*.npz')))for d in [R,R/'linear'] for k in (0,1)],flush=True)
 time.sleep(32)
