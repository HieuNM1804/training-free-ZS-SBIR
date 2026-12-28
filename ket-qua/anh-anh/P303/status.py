from access import remote
import sys
key=sys.argv[1]
assert key.isalnum()
print(remote(f'''print(sp.check_output(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader']).decode())
for j in [0,1]:
 d=Path('/kaggle/working/{key}')/str(j); print(j,(d/'log').read_text()[-1070:]);print([f.name for f in d.glob('*.npz')])'''))




