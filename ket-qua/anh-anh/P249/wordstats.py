from pathlib import Path
from data236 import read,R,np,base64,gzip,remote,get
p=Path(__file__).resolve().parent;src=[]
for k in [0,1]:
 _,_,_,_,_,ids,t=read(k);a=np.load(R/str(k)/'dominance.npz')['a'];src.append(np.column_stack([a[:,15:17],ids[:,0]]).astype('<u2'))
u=np.concatenate(src);raw=gzip.compress(u.tobytes(),mtime=0);s=base64.b64encode(raw).decode();print('compressed size',len(s));
print(remote("pp249=Path('/kaggle/working/path248a');print([p.name for p in pp249.glob('near*')])"))
if remote("print((pp249/'heldwords.bin').stat().st_size)").strip()!=str(len(raw)):
 for j in range(0,len(s),52000):
  remote("(pp249/'heldwords.bin').open('"+('wb' if not j else 'ab')+"').write(base64.b64decode('"+s[j:j+52000]+"'))")
print(remote("print((pp249/'nearcpu').read_text()[-300:]);print((pp249/'heldwords.bin').stat().st_size)"))
if remote("print((pp249/'near11.npy').exists())").strip()!='True':quit()
script='''import numpy as np,gzip
u=np.frombuffer(gzip.decompress(open('heldwords.bin','rb').read()),dtype='u2').reshape(-1,12);rr=[]
for i in ['00','01','10','11']:
 m=np.load('near'+i+'.npy');assert np.array_equal(m[:,0],np.arange(32875))
 for j in (0,1):
  a=u[:,j];b=u[:,1-j];ne=m[a];z=(ne==b[:,None]);rank=np.where(z.any(1),z.argmax(1),101)
  support=[(ne[:,1:k+1,None]==u[:,None,2:]).any(1).sum(1)for k in [10,100]]
  rr.extend([rank,*support])
np.save('wordstats.npy',np.stack(rr,1).astype('u1'))
'''
print(remote("(pp249/'wstats.py').write_text("+repr(script)+");print(sp.run([sys.executable,'wstats.py'],cwd=pp249,capture_output=True).stderr[-180:])"));get('/kaggle/working/path248a/wordstats.npy',p/'wordstats.npy');r=np.load(p/'wordstats.npy');assert len(r)==len(u);np.save(p/'wordrank.npy',r[:,::3])
