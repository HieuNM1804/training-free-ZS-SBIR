from send import R,run
import sys
print(run('''from pathlib import Path as _PP
for _pt in TAGS:
 _pfile=_PP('/content/fp80_b32/patchstudy')/(_pt+'.log')
 print(_pt,_pfile.read_text()[-1400:] if _pfile.exists() else 'missing')'''.replace('TAGS',repr(sys.argv[1:])), 'Patch gallery progress'))
