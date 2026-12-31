from ensemble49_collect import read,R
import hashlib,zlib,base64,csv,json,time

source=(R/'np5_stats.py').read_text(encoding='utf-8-sig')+'''
import hashlib,base64,json,zlib
_np5row=stats()
if _np5row:
    _np5data=base64.b64encode(zlib.compress(json.dumps(_np5row,allow_nan=False).encode())).decode()
    print('NP5DATA',len(_np5data),hashlib.sha256(_np5data.encode()).hexdigest())
'''
for i in range(30):
    msg=read(source)
    if 'NP5DATA ' in msg:break
    print(msg.strip()[-620:],flush=True)
    if 'Traceback' in msg:raise RuntimeError(msg)
    time.sleep(20)
assert 'NP5DATA ' in msg
n,sha=msg.rsplit('NP5DATA ',1)[1].split()[:2]
parts=[]
for a in range(0,int(n),2000):
    line=read(f'print("NP5_{a}",_np5data[{a}:{a+2000}])')
    part=line.rsplit('NP5_'+str(a)+' ',1)[1].split()[0]
    parts.append(part)
b=''.join(parts);assert hashlib.sha256(b.encode()).hexdigest()==sha
results,pairs,overlap=json.loads(zlib.decompress(base64.b64decode(b)))
by={(r[0],r[1]):r[4] for r in results};assert len(by)==40 and len(pairs)==20
for j,l,r,d,*rest in pairs:assert abs(by[j,l]-by[j,r]-d)<1e-6
for j,mu,*counts in overlap:
    assert sum(counts)==[14179,12694][int(j)-1] and abs(sum(i*v for i,v in enumerate(counts))/sum(counts)-mu)<1e-6
for suffix,header,table in [('', 'split method queries classes mAP precision sha256',results),('_pairs','split left right delta lo95 hi95 positive_classes classes up10_pct down10_pct',pairs),('_overlap','split mean shared0 shared1 shared2 shared3 shared4 shared5',overlap)]:
    dest=R/('np5'+suffix+'.csv')
    with dest.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(table)
    for row in table:print(*[round(v,4) if isinstance(v,float) else v for v in (row if suffix else row[:-1])])
