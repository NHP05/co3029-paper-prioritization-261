"""Publication graphics for a frozen release. No S24 leaderboard point is imputed."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from .report import HISTORY,FIG1,FIG2,NAMES,FAMILIES
from .pipeline import SUMMARY,PRED,PREV
from .inputs import SOURCES

PUBLIC={1:.60953,2:.63457,4:.64702,6:.65023,8:.65108,9:.65492,10:.66528,11:.66420,11.5:.66535,
        12.5:.66293,13:.66876,14:.66601,14.5:.66509,15:.66302,16:.66810,17:.66537,18:.66615,
        19:.66650,20:.64864,21:.66732,22:.66224,23:.66842}
NAVY='#142D47'
TEAL='#007F76'
GOLD='#C36725'
GREY='#50647A'
PALE='#DFE8EC'
BLUE='#3874A5'
OUT=Path('reports/figures')

def canvas(title,subtitle):
    fig=plt.figure(figsize=(13.5,8.45),facecolor='#FAFBFC')
    fig.text(.063,.947,title,color=NAVY,size=22,weight='bold',va='top')
    fig.text(.064,.888,subtitle,color=GREY,size=11.7,va='top')
    return fig

def style(ax,title,grid='x'):
    ax.set_facecolor('#FAFBFC')
    ax.set_title(title,loc='left',fontsize=13,fontweight='bold',pad=14,color=NAVY)
    ax.tick_params(labelsize=10,colors=NAVY,length=0,pad=6)
    for s in ax.spines.values(): s.set_visible(False)
    if grid: ax.grid(axis=grid,color=PALE,lw=.8)
    ax.set_axisbelow(True)

def save(fig,name,foot):
    fig.text(.064,.034,foot,fontsize=9.3,color=GREY)
    fig.savefig(OUT/name,dpi=300,facecolor=fig.get_facecolor())
    plt.close(fig)

def draw():
    OUT.mkdir(parents=True,exist_ok=True)
    a=json.loads(SUMMARY.read_bytes())
    z=np.load(PRED)
    s=np.load(SOURCES)
    b=a['best']
    fig=canvas('Full-depth fine-tuning and late fusion',
       'Session 24   /   Out-of-fold results on 1,781 papers     •     The first fold screens models. All five folds determine admission.')
    ax=fig.add_axes([.17,.568,.33,.215])
    style(ax,'A    Binary AUC by encoder')
    ax.axvline(.78,color=GREY,lw=1,ls='--')
    for i,(name,r) in enumerate(a['models'].items()):
        ax.scatter(r['pilot'],i,s=60,color=BLUE,zorder=3,label='Fold 0' if i==0 else None)
        ax.text(r['pilot'],i-.20,f"{r['pilot']:.4f}",color=BLUE,ha='center',fontsize=9)
        if 'full' in r:
            full=r['full']['auc']
            ax.plot([r['pilot'],full],[i,i],lw=2,color='#9CB5C4',zorder=1)
            ax.scatter(full,i,s=70,color=TEAL,marker='D',label='All folds' if i==0 else None,zorder=4)
            ax.text(full,i+.32,f"{full:.4f}",color=TEAL,ha='center',fontsize=9)
    ax.set_yticks(range(3),[NAMES[n] for n in a['models']])
    ax.set_ylim(2.54,-.5)
    ax.set_xlim(.748,.862)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=9)
    ax=fig.add_axes([.685,.528,.25,.27])
    names=['S23 clean','S21 stage 1']
    rows=[s['dual'][:-596],s['s21_stage1'][:-596]]
    for k,r in a['models'].items():
        if r['admitted']:
            rows.append(np.load(SOURCES.parent/'models'/f'full_{k}.npz')['oof'])
            names.append(k.upper() if k!='specter' else 'SPECTER2')
    data=np.stack([x[:,0]*x[:,1] for x in rows])
    corr=np.array([[spearmanr(x,y).statistic for y in data] for x in data])
    style(ax,'B    Gain correlations',None)
    ax.imshow(corr,cmap='GnBu',aspect='auto',vmin=.65,vmax=1)
    ax.set_xticks(range(len(rows)),names,fontsize=8)
    ax.set_yticks(range(len(rows)),names,fontsize=9)
    for (i,j),v in np.ndenumerate(corr):
        ax.text(j,i,f'{v:.3f}',ha='center',va='center',size=10,color='white' if v>.87 else NAVY)
    ax=fig.add_axes([.17,.126,.755,.25])
    style(ax,'C    Simulated HarmonicDCG on 298 papers')
    scores=[(n,h[3],h[4]) for n,h in HISTORY.items() if n!='S13H']+[
        (FAMILIES[k],v['top']['mean'],v['top']['p10']) for k,v in a['architecture'].items()]+[('Selected S24',b['mean'],b['p10'])]
    for j,(name,m,p10) in enumerate(scores):
        color=TEAL if j==len(scores)-1 else (GREY if j<3 else BLUE)
        ax.plot([p10,m],[j,j],color=color,lw=1.5,alpha=.65)
        ax.scatter([p10,m],[j,j],color=['#98ABBD',color],s=[26,48],zorder=4)
        ax.text(m+.0006,j,f'{m:.5f}',va='center',fontsize=9.4,color=color)
        ax.text(p10-.0006,j,f'{p10:.5f}',va='center',ha='right',fontsize=9,color=GREY)
    ax.set_yticks(range(len(scores)),[x[0] for x in scores])
    ax.set_ylim(len(scores)-.45,-.55)
    ax.set_xlim(min(x[2] for x in scores)-.004,max(x[1] for x in scores)+.004)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    save(fig,FIG1,'Left dot = P10. Right dot = mean. Family rows show unconstrained leaders. Selection also requires every guard. Historical validation splits vary.')
    fig=canvas('Submission history and final selection',
        'Session 24   /   Public scores are historical observations. The final submission has no verified leaderboard score yet.')
    ax=fig.add_axes([.095,.525,.845,.26])
    style(ax,'A    Best recorded Public score at each submission milestone','y')
    ax.plot(list(PUBLIC),list(PUBLIC.values()),color=BLUE,lw=1.8,marker='o',ms=4)
    for n,xy in [(1,(7,5)),(13,(-38,10)),(16,(3,10)),(20,(6,-13)),(23,(-6,11))]:
        ax.scatter(n,PUBLIC[n],s=54,color=TEAL if n==23 else NAVY,zorder=4)
        ax.annotate(f'S{n}   {PUBLIC[n]:.5f}',(n,PUBLIC[n]),xytext=xy,textcoords='offset points',color=NAVY,size=9.5,weight='bold')
    ax.axvspan(23.6,24.4,color=PALE)
    ax.text(24,.633,'Pending',rotation=90,ha='center',va='center',color=GREY)
    ax.set_xticks(range(1,25))
    ax.set_ylim(.605,.679)
    ax.set_xlim(.7,24.5)
    ax=fig.add_axes([.12,.125,.352,.27])
    style(ax,'B    Top-10 rank shifts vs S23  ·  lower is better')
    old=pd.read_csv(PREV)
    old['rank']=old.priority.rank(ascending=False)
    cur=pd.DataFrame(dict(id=z['test_ids'],priority=z['priority']))
    cur['rank']=cur.priority.rank(ascending=False)
    top_ids=cur.nsmallest(7,'rank')['id'].tolist()
    old_map=old.set_index('id')['rank'].to_dict()
    cur_map=cur.set_index('id')['rank'].to_dict()
    for j,k in enumerate(top_ids):
        r=int(old_map[k])
        now=int(cur_map[k])
        ax.plot([r,now],[j,j],color='#A4B6C6',lw=2)
        ax.scatter(r,j,color=GREY,s=32,zorder=3)
        ax.scatter(now,j,color=TEAL,s=55,zorder=4,marker='D')
        ax.text(max(r,now)+2,j,f'{r} → {now}',va='center',fontsize=9,color=NAVY)
    ax.set_yticks(range(len(top_ids)),[f'#{j+1}' for j in range(len(top_ids))])
    ax.set_xlim(0,72)
    ax.set_ylim(6.6,-.6)
    ax=fig.add_axes([.592,.14,.34,.255])
    style(ax,'C    Diversity relative to S24','both')
    diffs=a['diversity']
    xs=[d['spearman'] for d in diffs.values()]
    ys=[d['changes'] for d in diffs.values()]
    for k,x,y in zip(diffs,xs,ys):
        pick=k==a['recommended'][1]
        ax.scatter(x,y,color=TEAL if pick else GREY,s=90 if pick else 54,zorder=3)
        dy=10 if y==max(ys) or y==min(ys) else -17
        ax.annotate(k+(' · selected' if pick else ''),(x,y),xytext=(0,dy),ha='center',
                    textcoords='offset points',color=TEAL if pick else NAVY,weight='bold',fontsize=9.5)
    ax.set_xlim(min(xs)-.012,max(xs)+.012)
    ax.set_ylim(min(ys)-5,max(ys)+6)
    ax.set_xlabel('Spearman ρ across all 596 priorities',fontsize=9.5,color=GREY)
    ax.set_ylabel('Changed papers',fontsize=9.5,color=GREY)
    save(fig,FIG2,'S3, S5 and S7 have no independent archived score. S12.5 and S14.5 are shown at their own milestones. Ranks compare S23 (circle) with S24 (diamond).')

if __name__=='__main__': draw()
