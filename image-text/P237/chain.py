from choose237 import *
from pull import pull
from tlaunch import deploy
while not all((A/'sensitivity237k2'/str(i)/'done.json').exists()for i in range(2)):
    time.sleep(15)
select()
deploy('sensitivity237t')
pull('sensitivity237t')
