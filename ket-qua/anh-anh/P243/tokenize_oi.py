from pathlib import Path
import csv,hashlib,numpy as np,importlib.util as util,sys,base64,zlib
p=Path('ket-qua/anh-anh/P243');v=Path('.review/official-openimages-v7-all.csv');assert hashlib.sha256(v.read_bytes()).hexdigest()=='84a4373a0efb7fd6d93fe19b0e7ceb6c1b855c233d13b9b78a9a33655c9fdce3'
f=Path(util.find_spec('clip').origin).parent/'simple_tokenizer.py';st=util.spec_from_file_location('simple_tokenizer',f);mod=util.module_from_spec(st);st.loader.exec_module(mod);tok=mod.SimpleTokenizer()
names=[r['DisplayName']for r in csv.DictReader(v.open(encoding='utf8'))];assert len(names)==20931
w=[tok.encode('a drawing of a '+n+'.') for n in names];t=[tok.encode('a photo of the '+n+'.') for n in names];assert all(x[:4]==[320,3610,539,320] and y[:4]==[320,1125,539,518] and x[4:]==y[4:] for x,y in zip(w,t));print(len(w),len(set(names)),max(map(len,w)));x=np.zeros((len(w),max(map(len,w))-3),dtype='<u2');
for j,z in enumerate(w):x[j,:len(z)-3]=z[4:]+[49407]
print(x.shape,len(zlib.compress(x.tobytes())),hashlib.sha256(x.tobytes()).hexdigest());(p/'oi.z').write_bytes(zlib.compress(x.tobytes(),9))
