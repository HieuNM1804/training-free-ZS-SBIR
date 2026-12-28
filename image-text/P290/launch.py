import sys,subprocess as sp
sp.check_call([sys.executable,'-Bu','../run290.py',sys.argv[1]])
sp.check_call([sys.executable,'-Bu','../probe.py',sys.argv[1]])
