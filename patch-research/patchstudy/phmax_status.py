from strokegrid_status import remote
from pathlib import Path
import time,sys
src="""from pathlib import Path as _ph
print(_ph('/content/fp80_b32/patchstudy/phmax.log').read_text()[-1800:])"""
for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 1):
    if i:time.sleep(22)
    s=remote(src,'Photo patch max progress')
    print(s if not i or 'Error' in s else s[-450:],flush=True)
    if any(k in s for k in ('DONE','Error','Traceback')):break
