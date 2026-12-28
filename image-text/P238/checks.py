from audit import *
from access import remote,get
def fetch():
 for i,key in [(238,'cls238d'),(239,'context239a'),(240,'binding240a'),(241,'pair241a'),(242,'gate242a'),(243,'oi243a'),(244,'loc244a'),(245,'rel245a'),(246,'lev246a'),(247,'null247a'),(248,'path248a'),(249,'med249a'),(250,'patch250a'),(251,'span251a'),(252,'mult252a'),(253,'box253a'),(254,'nested254a'),(255,'support255a'),(256,'role256c'),(257,'exclusive257a'),(258,'depth258a'),(259,'bridge259a'),(260,'grid260a'),(261,'word261a'),(262,'group262a'),(263,'random263a'),(264,'specific264a'),(265,'inflow265a'),(266,'axial266a'),(267,'aligned267a'),(268,'bound268a'),(269,'debit269a'),(270,'ordinal270a'),(271,'referent271a'),(272,'flow272a'),(273,'alias273a'),(274,'halves274a'),(275,'pos275a'),(276,'tail276a'),(277,'precision277a'),(278,'amb278a'),(279,'support279a'),(280,'cut280a'),(281,'latent281a'),(282,'polar282a'),(283,'loo283a'),(284,'num284b')]:
  for j in [1,0]:
   p=A.parent/('P'+str(i))/key/str(j)/('checks%d.json'%i);r=f'/kaggle/working/{key}/{j}/'+p.name
   if not p.exists() and remote(f"print(Path('{r}').exists())").strip()=='True':get(r,p)
   if p.exists():print(i,j,json.loads(p.read_text())['route%d'%i]);
if __name__=='__main__':fetch()







