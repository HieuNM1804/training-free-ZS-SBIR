from receive import *
orig=read(D/'lock.json'); files={}
with tarfile.open(D/'sealed.tgz') as z:
 for k,h in orig['files'].items():
  files[k]=z.extractfile(k).read();assert sha(files[k])==h
k='image/experiments/one_sketch/evaluate.py';assert files[k].count(b'values[i],pairs,_=measure')==1
files[k]=files[k].replace(b'values[i],pairs,_=measure',b'values[i],pairs=measure');compile(files[k],k,'exec');(W/k).write_bytes(files[k]);name='image/lock92.json';x=json.loads(files[name]);x[k[6:]]=sha(files[k]);files[name]=json.dumps(x,indent=2).encode();assert x[k[6:]]==sha(files[k].replace(b'\r\n',b'\n'))
while True:
 r=status()
 if all(a[2] is not None for a in r):break
 time.sleep(20)
assert all(a[2]==1 and not a[3] and 'expected 3, got 2' in a[4] for a in r)
lock.update(technical_fix=dict(original=started['lock'],time=datetime.datetime.now().astimezone().isoformat(),reason='Both jobs raised before saving any AP. Unpack the two fields returned by measure.',changed=[k,name]))
lock['files']={k:sha(v) for k,v in files.items()};files['lock.json']=json.dumps(lock,indent=2).encode();D=D/'repair';D.mkdir();stream=io.BytesIO()
with tarfile.open(fileobj=stream,mode='w') as t:
 for k,v in sorted(files.items()):
  inf=tarfile.TarInfo(k);inf.size=len(v);t.addfile(inf,io.BytesIO(v))
(D/'sealed.tgz').write_bytes(gzip.compress(stream.getvalue(),mtime=0));(D/'lock.json').write_bytes(files['lock.json']);print(sha(files['lock.json']))
for a in ['start','receive','score']:
 p=W/(a+'.py');s=p.read_text().replace('P117\'','P117r\'').replace('jobs117','jobs117r')
 if a=='score':s=s.replace('from receive import','from receive_fixed import').replace("D.parent/'P115'","D.parents[1]/'P115'")
 else:s=s.replace('from freeze import *',"from freeze import *\nD=D/'repair'")
 (W/(a+'_fixed.py')).write_bytes(s.encode())
