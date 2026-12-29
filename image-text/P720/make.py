from pathlib import Path
import json,hashlib
f=Path('freeze.json').read_bytes();s=json.loads(f)['selection'];g=hashlib.sha256(f).hexdigest()
Path('p721.py').write_text(Path('base.py').read_text()+f'choices={s!r}\nfreeze={g!r}\n'+Path('testpart.py').read_text())
