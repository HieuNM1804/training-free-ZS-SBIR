from access import *
A=Path(__file__).parent
def status():
 print(remote("print(sp.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader']).decode());print([(str(p),p.read_text()[-205:])for p in Path('/kaggle/working').glob('sensitivity237*/*/log')])"))
if __name__=='__main__':status()

