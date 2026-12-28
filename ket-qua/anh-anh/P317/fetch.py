from access import *
A=Path(__file__).resolve().parent
def retry(fn,*args):
 for attempt in range(8):
  try:return fn(*args)
  except PermissionError:
   if attempt==7:raise
   time.sleep(1+attempt)
for i in [0,1]:
 base=f'/kaggle/working/wrong308a/{i}/'
 for m in range(80):
  line=retry(remote,f"p=Path('{base}');print((p/'log').read_text()[-120:]);print((p/'candres317.log').read_text()[-670:])")
  print(i,line,flush=True)
  if 'Error' in line:raise RuntimeError(line)
  if 'done' in line:break
  time.sleep(8)
 else:raise TimeoutError(base)
 for name in ('encoded.json','candres317.npz'):
  retry(get,base+name,A/(str(i)+name))
