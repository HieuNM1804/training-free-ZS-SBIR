import sys,io,zipfile,json,hashlib
from pathlib import Path as P
sys.path.insert(0,'../../.review');import rg_bridge as b
src=P('docs/results/one-sketch');d=src/'replay'
for f,h in json.loads((src/'pre.json').read_text()).items():assert hashlib.sha256(P(f).read_bytes()).hexdigest()==h
blob=b.pack(P('.'),['experiments/one_sketch/worker.py','experiments/one_sketch/paired_stats.py','experiments/ext1_pair_replay/role_zsingle.py','experiments/ext1_pair_replay/native_ids.npy','baselines/text601_k8_sum/native_clip.py','tf_sbir/*.py','docs/results/one-sketch/*.md'])
z=io.BytesIO(blob)
with zipfile.ZipFile(z,'a',zipfile.ZIP_DEFLATED) as out:out.writestr('experiments/one_sketch/evaluate.py',(d/'evaluate.py').read_bytes())
assert 'OK' in b.run("assert sq_home.name=='sq_go06' and not (sq_home.parent/'sq_go06r').exists();print('OK')",'chk')
b.send(z.getvalue(),'sq_go06r','replay6')
b.run("""import subprocess,sys
import threading
sq_rhome=sq_home.parent/'sq_go06r'
def start_sq6r(proc,workdir):
    global sq_rproc
    proc.wait()
    with (workdir/'log').open('xb') as sq_rlog:
        sq_rproc=subprocess.Popen([sys.executable,'-u','-m','experiments.one_sketch.evaluate','out'],cwd=workdir,stdin=subprocess.DEVNULL,stdout=sq_rlog,stderr=subprocess.STDOUT,start_new_session=True)
sq_rthread=threading.Thread(target=start_sq6r,args=(sq_proc,sq_rhome),daemon=True)
sq_rthread.start()
print('sequential replay scheduled',sq_rhome.name)""",'sq_start_r')
