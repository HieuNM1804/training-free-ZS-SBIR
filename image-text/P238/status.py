from access import *
print(remote('''for key in ['oi243a','loc244a','rel245a','lev246a','null247a','path248a','med249a','patch250a','span251a','mult252a','box253a','nested254a','support255a','role256c','exclusive257a','depth258a','bridge259a','grid260a','word261a','group262a','random263a','specific264a','inflow265a','axial266a','aligned267a','bound268a','debit269a','ordinal270a','referent271a','flow272a','alias273a','halves274a','pos275a','tail276a','precision277a','amb278a','support279a','cut280a','latent281a','polar282a','loo283a','num284b']:
 for j in [1,0]:
  p=Path('/kaggle/working')/key/str(j)
  if not p.exists():continue
  print(key,j,[(f.name,'done' if f.name=='log' and (p/'done.json').exists() else f.read_text()[-430:] if 'Error' in f.read_text()[-400:] else f.read_text()[-72:])for f in p.glob('*log')])
print(sp.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader']).decode())'''))






