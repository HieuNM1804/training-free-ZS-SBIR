from jupyter24 import API
from pathlib import Path
import json,time,hashlib,base64
class SketchKernel:
 def __init__(self):
  self.api=API();self.note=next(n for n in self.api.tool('list_open_notebooks')['structuredContent']['notebooks'] if n['notebook_uri'].endswith('/training-free.ipynb'));self.cid=None
 def call(self,name,**kw):
  r=self.api.tool(name,notebook_uri=self.note['notebook_uri'],**kw)
  if 'structuredContent' not in r:raise RuntimeError(str(r)[:400])
  return r['structuredContent']
 def snap(self):return self.call('list_notebook_cells')
 def ids(self):return [(c['cell_id'],c['source_fingerprint'])for c in self.snap()['cells']if c['cell_id']!=self.cid]
 def __enter__(self):
  assert not self.note['dirty'] and self.call('get_kernel_info')['kernel']['state']=='idle';self.before=self.ids();self.seq=0;return self
 def run(self,code):
  self.seq+=1;prefix=f'TFSBIR:{self.seq}:';s=self.snap();kw=dict(expected_notebook_version=s['notebook_version'],reveal_cell=False);src='# SBIR temporary diagnostic\nexec('+repr('import os,sys,base64,hashlib,json,subprocess as sp\nfrom pathlib import Path\nprint('+repr(prefix)+',end="")\n'+code)+',{})'
  if self.cid is None:
   r=self.call('insert_cell',position={'mode':'at_end'},cell={'kind':'code','language':'python','source':src},**kw);self.cid=r['changed_cell_ids'][0]
  else:r=self.call('replace_cell_source',cell_id=self.cid,expected_cell_source_fingerprint=self.h,source=src,**kw)
  self.h=r['cells'][0]['source_fingerprint'];time.sleep(.15);self.call('execute_cells',cell_ids=[self.cid],expected_cell_source_fingerprint_by_id={self.cid:self.h},timeout_ms=25000,reveal_cell=False)
  for _ in range(50):
   time.sleep(.25);out=self.call('read_cell_outputs',cell_id=self.cid)['outputs'];text=''.join(o.get('text','') for o in out)
   if text.startswith(prefix) and text.endswith('\n'):return text[len(prefix):].strip()
  raise RuntimeError(str(out)[:320])
 def __exit__(self,*exc):
  try:
   if self.cid:
    for attempt in range(4):
     time.sleep(.4);s=self.snap();c=next(x for x in s['cells']if x['cell_id']==self.cid)
     assert c['source_fingerprint']==self.h and 'SBIR temporary diagnostic' in c['source_preview']
     try:self.call('delete_cell',cell_id=self.cid,expected_notebook_version=s['notebook_version'],reveal_cell=False);break
     except RuntimeError as e:
      if 'NotebookChanged' not in str(e) or attempt==3:raise
    assert self.ids()==self.before;print('restored',len(self.before))
  finally:self.api.close()
