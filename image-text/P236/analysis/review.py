from study import *
from cross import cross
from within import paired
from link import link
from linear import analyse
import traceback

def check():
 print(time.ctime(),[(a,b[-60:])for a,b in json.loads(state())]);print(remote("print([(str(p.parent),p.read_text()[-235:])for key in ['cause236s','cause236check']for p in (Path('/kaggle/working')/key).glob('*/log')])"));print([len(list((d/str(k)).glob('[0-9]*.npz')))for d in [R,R/'linear'] for k in (0,1)])

def collectall():
 for k in (0,1):
  p=R/str(k);f=p/'checks.json'
  if not f.exists() and 'True' in remote(f"print(Path('/kaggle/working/cause236check/{k}/checks.json').exists())"):get(f'/kaggle/working/cause236check/{k}/checks.json',f)
  if f.exists():print('Check',k,json.loads(f.read_text())['soft'])
  if (p/'done.json').exists():
   z=study(k);p1=paired(k);l=link(k);print(k,z['n'],z['unknown'],z['nname']);print('prompts',p1['prompts']);print('within',p1['sources'],[(i,u)for i,u in p1['within'].items() if i in ['VRoute','CLIP','DRoute-VRoute','CRoute-VRoute']]);
   for name,t in z['modes'].items():print(name,*[round(t[j],2)for j in ['ap','ap200','empty']],t['d200'],round(t.get('name',0),2))
   print(l['empty']);print(z['change']['dot']);print(l['cross']['dot']);print('norm',l['norm']);print('new',l['blank_dot_only'],l['blank_cos_only']);print(l['loss']['dot'])
   if (R/'linear'/str(k)/'done.json').exists():
    s=analyse(k);print('linear',[(a,b['diff'],b['empty'],b['rescue'],b['breaks'],b['replicate'][0]) for a,b in s.items()])
 if all((R/str(k)/'done.json').exists() for k in (0,1)):print('common',cross()['all']['DRoute'])
if __name__=='__main__':check();collectall()
