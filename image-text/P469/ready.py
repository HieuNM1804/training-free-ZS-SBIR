from kernel import SketchKernel
class Ready(SketchKernel):
 def __enter__(self):
  info=self.call('wait_for_kernel_ready',timeout_ms=10000);s=info['kernel'];print(info['ready'],s['state'],s['kernel_label'],self.note['dirty'])
  assert info['ready'] and not s['requires_user_interaction'] and not self.note['dirty'] and s['state'] in ('unknown','idle') and not s['pending_action']
  self.before=self.ids();self.seq=0;return self
if __name__=='__main__':
 with Ready() as k:
  print(k.run('''print(os.getcwd(),os.getpid(),Path('/kaggle/working').exists());print([p.name for p in Path('/kaggle/working').iterdir()][:16] if Path('/kaggle/working').exists() else 'no kaggle')
for d in Path('/kaggle/working/wrong308a').glob('[01]'):print(d,(d/'log').read_text()[-440:],[(x.name,x.stat().st_size)for x in d.glob('*.bin')],Path('/proc',(d/'pid').read_text()).exists())'''))
