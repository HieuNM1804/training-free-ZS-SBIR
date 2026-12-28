from access import *
for _ in range(65):
 a=remote("print(json.dumps([[str(p.parent),p.read_text()[-320:],(p.parent/'source.json').exists()] for p in sorted(Path('/kaggle/working/cause236p').glob('*/log'))]))");print(time.ctime(),a[-190:],flush=True)
 if 'Error' in a:print(a);break
 for j,(_,_,ok)in enumerate(json.loads(a)):
  if ok:
   for f in ['source.json','source.npz']:get('/kaggle/working/cause236p/'+str(j)+'/'+f,R/str(j)/f)
 if all(ok for _,_,ok in json.loads(a)):break
 time.sleep(20)
