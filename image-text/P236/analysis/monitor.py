from run import *
job='/kaggle/working/cause236'
paths=[job+'b/0',job+'a/1']
def state():
 return remote(f"print(json.dumps([(len(list(Path(d).glob('part*.npz'))),(Path(d)/'log').read_text()[-480:]) if Path(d).exists() else None for d in {paths!r}]))")
if __name__=='__main__':
 for _ in range(35):
    res=remote("print((Path('/kaggle/working/cause236a/0/log')).read_text()[-1300:])")
    if 'Error' in res:
        print(res);time.sleep(3);from restart import start
        start('cause236b');break
    print(res[-130:]);time.sleep(12)
 print(state())
