from data236 import *
p=Path('ket-qua/anh-anh/P249');pr='/kaggle/working/path248a';s=(p/'rank_pairs.py').read_text().replace('__pairs__',repr((p/'pairs.txt').read_text()));print(remote("pp249=Path('/kaggle/working/path248a');print((pp249/'nearcpu').read_text()[-420:]);print([p.name for p in pp249.glob('near*')]);print(Path('/kaggle/working/med249a/1/log').read_text()[-170:])"));
if remote("print('done' in (pp249/'nearcpu').read_text())").strip()=='True':
 print(remote("(pp249/'ranks.py').write_bytes(base64.b64decode('"+base64.b64encode(s.encode()).decode()+"'));print(sp.check_output([sys.executable,'ranks.py'],cwd=pp249))"));get(pr+'/wordrank.npy',p/'wordrank.npy')
