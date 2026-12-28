from pathlib import Path
import csv,hashlib,numpy as np,importlib.util as util,sys,base64,zlib
p=Path('ket-qua/anh-anh/P253');v=Path('.review/official-openimages-v7-boxable.csv');assert hashlib.sha256(v.read_bytes()).hexdigest()=='1839e0e7e84130ae281f7f67413768601b031581c0c42e7fc17527b8e2a99aa9'
f=Path(util.find_spec('clip').origin).parent/'simple_tokenizer.py';st=util.spec_from_file_location('simple_tokenizer',f);mod=util.module_from_spec(st);st.loader.exec_module(mod);tok=mod.SimpleTokenizer()
names=[r['DisplayName']for r in csv.DictReader(v.open(encoding='utf8'))];assert len(names)==601
w=[tok.encode('a drawing of a '+n+'.') for n in names];t=[tok.encode('a photo of the '+n+'.') for n in names];assert all(x[:4]==[320,3610,539,320] and y[:4]==[320,1125,539,518] and x[4:]==y[4:] for x,y in zip(w,t));print(len(w),len(set(names)),max(map(len,w)));x=np.zeros((len(w),19),dtype='<u2');
for j,z in enumerate(w):x[j,:len(z)-3]=z[4:]+[49407]
print(x.shape,len(zlib.compress(x.tobytes())),hashlib.sha256(x.tobytes()).hexdigest());(p/'oi.z').write_bytes(zlib.compress(x.tobytes(),9))
