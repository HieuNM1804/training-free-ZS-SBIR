"""Export descriptive paired AP diagnostics after all full evaluations finish."""
from pathlib import Path
import csv,json,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('/kaggle/working/clip-rank');O=P/'text-mmr-fixed-v1'

def main():
    state=json.loads((O/'pipeline.json').read_text());assert state['phase']=='complete',state
    summary=json.loads((O/'comparison.json').read_text())
    columns=['split','query_index','baseline_ap','method_ap','delta_ap','baseline_redundancy','method_redundancy','baseline_relevance','method_relevance','top8_overlap']
    with (O/'paired-query-diagnostics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for report in summary['results']:
            split=report['split'];d=torch.load(O/(split+'-diagnostics.pt'),map_location='cpu',weights_only=True)
            assert len(d['ap'])==report['queries']
            for i in range(len(d['ap'])):
                writer.writerow(dict(split=split,query_index=i,baseline_ap=float(d['baseline_ap'][i]),
                    method_ap=float(d['ap'][i]),delta_ap=float(d['ap'][i]-d['baseline_ap'][i]),
                    baseline_redundancy=float(d['baseline_statistics'][i,0]),method_redundancy=float(d['statistics'][i,0]),
                    baseline_relevance=float(d['baseline_statistics'][i,1]),method_relevance=float(d['statistics'][i,1]),
                    top8_overlap=float(d['statistics'][i,2])))
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    for ax,r in zip(axes,summary['results']):
        bins=r['diagnostics']['baseline_redundancy_quartiles']
        ax.bar([1,2,3,4],[100*b['delta_mAP'] for b in bins],color='#356c96')
        ax.axhline(0,color='black',linewidth=0.8);ax.set_title(r['split'])
        ax.set_xticks([1,2,3,4]);ax.set_xlabel('Baseline text redundancy quartile')
        ax.set_ylabel('Paired AP change (percentage points)')
    fig.suptitle('Fixed text MMR: descriptive unseen analysis')
    fig.savefig(O/'redundancy-quartiles.png',dpi=160)
    fig.savefig(O/'redundancy-quartiles.pdf');plt.close(fig)
    print('DIAGNOSTICS_EXPORTED',sum(r['queries'] for r in summary['results']),flush=True)
if __name__=='__main__':main()
