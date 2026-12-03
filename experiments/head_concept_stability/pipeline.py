from pathlib import Path
import json,os,shutil,subprocess,sys,traceback
O=Path('/kaggle/working/clip-rank/head-concept-stability-v1')
def state(phase,**kw):(O/'pipeline.json').write_text(json.dumps(dict(phase=phase,pid=os.getpid(),**kw),indent=2))
def main():
 O.mkdir(exist_ok=True);(O/'run.lock').open('x').close()
 source=O/('source-'+str(os.getpid()));shutil.copytree(Path(__file__).parent,source,ignore=shutil.ignore_patterns('__pycache__'))
 state('running',source=str(source))
 try:
  with (O/'run.log').open('x') as log:
   subprocess.run([sys.executable,'-u',str(source/'run.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
  state('complete',source=str(source))
 except Exception:
  state('failed',source=str(source),error=traceback.format_exc());raise
if __name__=='__main__':main()
