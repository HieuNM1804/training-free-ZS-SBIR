import subprocess as sp,sys,os,json,ctypes as c
from pathlib import Path
lib=c.CDLL('libseccomp.so.2');lib.seccomp_init.restype=c.c_void_p
ctx=c.c_void_p(lib.seccomp_init(0x7fff0000))
for n in [b'connect',b'sendto',b'sendmsg',b'sendmmsg']:
 assert lib.seccomp_rule_add(ctx,0x5000d,lib.seccomp_syscall_resolve_name(n),0)==0
assert lib.seccomp_load(ctx)==0
print('offline',os.getpid())
probe_rc=sp.call([sys.executable,'-Bu','audit/probe.py','.','lock92.json','probe'])
report=json.loads(Path('probe/result.json').read_bytes())
print('probe',report)
assert report['numeric_and_fixed']
for i in range(6):
 assert json.loads(Path(f'probe/{i}-exit.json').read_bytes())==dict(rejected=True,status=0)
for f in Path('probe').glob('*-[0-9].json'):
 for r in json.loads(f.read_bytes())['checks'].values():
  assert r['passed'] and r['aligned']['exact'] and r['max_abs']==0
  assert r['raw']['affected']==r['kd']['affected']==0
if probe_rc:print('Native KD tie order differs under gallery permutation; preserve and report. Diagnostic only.')
sp.check_call([sys.executable,'-Bu','-m','experiments.one_sketch.evaluate','full','--full'])
