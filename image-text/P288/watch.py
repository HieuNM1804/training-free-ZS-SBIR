from access import *
for _ in range(int(sys.argv[1])):
 s=remote('''for j in (0,1):
 d=Path('/kaggle/working/rank288a')/str(j);a=Path('/kaggle/working/cap287a')/str(j)
 print(j, (a/'log').read_text()[-110:], (d/'log').read_text()[-270:],(d/'eval.log').read_text()[-550:] if (d/'eval.log').exists() else '',(d/'done.json').exists())
''');print(time.ctime(),s,flush=True)
 if 'Error' in s or s.count('True')>=2:break
 if int(sys.argv[1])>1:time.sleep(50)
