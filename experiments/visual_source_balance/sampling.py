import re,hashlib
def pick(ids):
 groups={}
 for i,f in enumerate(ids):groups.setdefault(re.sub(r'-[0-9]+\.png$','',f),[]).append(i)
 out=[min(groups[g],key=lambda i:hashlib.sha256(('42'+ids[i]).encode()).digest())for g in sorted(groups)]
 assert len(out)==2500 and all(len(set(ids[k].split('/')[1]for k in out[j:j+100]))==1 for j in range(0,2500,100));return out
