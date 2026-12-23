"""Export complete unseen search tables and scientific parameter curves."""
from pathlib import Path
import csv,json,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('/kaggle/working/clip-rank');O=P/'unseen-tuning-601-v3'

def main():
    state=json.loads((O/'pipeline.json').read_text());assert state['phase']=='complete',state
    shutil.copy2(__file__,O/'report-export.py')
    rows=[json.loads(p.read_text()) for p in (O/'results').glob('*.json')]
    rows.sort(key=lambda r:(r['split'],r['k'],r['beta']))
    fields=['split','stage','k','beta','mAP','precision','queries','gallery','seconds']
    with (O/'all-configurations.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        writer.writerows({k:r[k] for k in fields} for r in rows)
    per_k=[]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
        for k in [2,4,8,16,32,64,128]:
            group=[r for r in rows if r['split']==split and r['k']==k]
            best=min(group,key=lambda r:(-r['mAP'],-r['precision'],abs(r['beta']-30),r['beta']))
            per_k.append({key:best[key] for key in fields})
            ax.plot([r['beta'] for r in group],[100*r['mAP'] for r in group],marker='.',label=f'k={k}')
        winner=json.loads((O/(split+'.json')).read_text())
        ax.scatter([winner['beta']],[100*winner['mAP']],marker='*',s=100,color='black',zorder=10,label='KD-SBIR replay')
        ax.set_xscale('log',base=2);ax.set_xlabel('Cosine logit multiplier beta')
        ax.set_ylabel('mAP@200 (%)' if split=='sketchy_2' else 'mAP (%)')
        ax.set_title(split+' | tuned on unseen, not zero-shot')
        ax.grid(alpha=0.25);ax.legend(ncol=4,fontsize=8)
        fig.savefig(O/(split+'-parameter-curves.png'),dpi=170)
        fig.savefig(O/(split+'-parameter-curves.pdf'));plt.close(fig)
    (O/'best-per-k.json').write_text(json.dumps(per_k,indent=2))
    print('EXPORT_COMPLETE',len(rows),'configurations',len(per_k),'per-k winners',flush=True)

if __name__=='__main__':main()
