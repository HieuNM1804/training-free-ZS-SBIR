import csv,numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
P=Path(__file__).resolve().parent
rows=lambda n:list(csv.DictReader((P/f'profile_{n}.csv').open(encoding='utf-8-sig')))
fig=plt.figure(figsize=(11.6,8.9),facecolor='white'); grid=fig.add_gridspec(2,2,left=.14,right=.97,top=.847,bottom=.133,hspace=.4,wspace=.16,height_ratios=[1.6,1]);fig.text(.5,.959,'Patch nào cho AP cao nhất trên từng sketch?',ha='center',fontsize=20,weight='bold',color='#152c47');fig.text(.5,.917,'Nhóm có một patch thắng duy nhất và vượt FP từ 10 điểm AP trở lên',ha='center',fontsize=13)
metrics=['att','ink','norm','head5','cos'];names=['Attention','Lượng mực','Độ lớn vector','Số head xếp top 5','Cosine với FP']
for j in [1,2]:
 r=next(x for x in rows('maps') if int(x['split'])==j and x['subset']=='strict10');a=100*np.array(list(r.values())[2:],float).reshape(7,7);assert abs(a.sum()-100)<.001
 d={x['feature']:x for x in rows('runnerup') if int(x['split'])==j};ax=fig.add_subplot(grid[0,j-1]);ax.imshow(a,vmin=0,vmax=9,cmap='Blues');ax.set_axis_off();ax.set_title(f"Ext-{j}    ·    {d['att']['n']} sketch",fontsize=14,weight='bold')
 for (i,k),v in np.ndenumerate(a):ax.text(k,i,f'{v:.1f}',ha='center',va='center',color='white' if v>5 else '#122b43',size=10)
 ax=fig.add_subplot(grid[1,j-1]);lo,x,hi=np.array([[float(d[m][k])*100 for m in metrics] for k in ['prob_low','prob_win','prob_high']]);assert ((x>=lo)&(x<=hi)).all();ax.axvline(50,ls='--',color='#85949f');ax.errorbar(x,np.arange(5),xerr=[x-lo,hi-x],fmt='o',color='#07796b',capsize=4);ax.set(xlim=(44,63),ylim=(4.7,-.7),yticks=np.arange(5),xticks=[45,50,55,60],yticklabels=names if j==1 else []);ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.set_title('Tỷ lệ patch thắng có giá trị cao hơn ô về nhì (%)',size=11)
 for i,y in enumerate(x):ax.text(hi[i]+.5,i,f'{y:.1f}',va='center',size=10)
 print(j,a[2:5,2:5].sum(),x)
fig.text(.5,.052,'Mỗi ô ghi % số lần thắng tại vị trí đó. Đoạn ngang là khoảng tin cậy 95% theo lớp. Giá trị bằng nhau tính nửa lần.',ha='center',fontsize=10)
p=P/'profile49_map.png';fig.savefig(p,dpi=170,bbox_inches="tight",pad_inches=0.23);Image.open(p).verify();print(p,p.stat().st_size)

