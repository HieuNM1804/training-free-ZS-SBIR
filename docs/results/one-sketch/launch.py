from pathlib import Path as P
import sys
sys.path.insert(0,'../../.review')
import rg_bridge as b
name=sys.argv[1]
if name.startswith('go'):
 blob=b.pack(P('.'),['experiments/one_sketch/*.py','experiments/one_sketch/word_banks.json', 'experiments/ext1_pair_replay/role_zsingle.py', 'experiments/ext1_pair_replay/native_ids.npy', 'experiments/ext1_pair_replay/refine_descriptor.py', 'experiments/fixed_prefix_routing/tokens.json', 'baselines/text601_k8_sum/native_clip.py', 'tf_sbir/*.py', 'docs/results/one-sketch/pilot08.md'])
 b.send(blob,'sq_'+name,'sq_src')
 b.run(f"""import subprocess,sys
from pathlib import Path
sq_home=Path('/kaggle/working/sq_{name}')
with (sq_home/'log').open('xb') as sq_log:
    sq_proc=subprocess.Popen([sys.executable,'-u','-m','experiments.one_sketch.evaluate','out'],cwd=sq_home,stdin=subprocess.DEVNULL,stdout=sq_log,stderr=subprocess.STDOUT,start_new_session=True)
print(sq_proc.pid)""",'sq_start')
else:
 b.run("""print('status',sq_proc.poll());print((sq_home/'log').read_text()[-1100:]);print([(x.name,x.stat().st_size) for x in (sq_home/'out').glob('*')]);print((sq_home/'out/worker.stderr').read_text()[-1000:] if (sq_home/'out/worker.stderr').exists() else '')""",'sq_status')
