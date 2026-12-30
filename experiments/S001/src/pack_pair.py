from pathlib import Path as P
from zipfile import ZipFile,ZIP_DEFLATED
import os
r=P(os.getenv('FP_RUN','/kaggle/working/fp_pair_30'))
with ZipFile(r/'interaction.zip','w',compression=ZIP_DEFLATED) as z:
 for i in (1,2):
  w=r/f'sketchy_{i}'
  assert 'done' in (w/'interaction.log').read_text() and (w/'responses.done').exists()
  for key in ['interaction.npz','nulls.log','nulls.npz','replace.npz','replace.log','cutoff.npz','cutoff.log','responses.log','interaction.log']:
   z.write(w/key,f'{i}/{key}')
print((r/'interaction.zip').stat().st_size)



