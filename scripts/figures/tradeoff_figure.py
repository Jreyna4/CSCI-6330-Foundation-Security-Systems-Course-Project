import pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':7.5,'axes.linewidth':0.6})
d=pd.read_csv('results_final/final/primary_tradeoff_test.csv')
fig,ax=plt.subplots(figsize=(3.45,2.45))
lab={'FedAvg':(27.4,6.35,'center'),'Unweighted mean':(26.0,8.75,'left'),'Trimmed mean':(25.2,7.45,'center'),
     'Median':(23.3,6.95,'center'),'Krum':(19.7,11.75,'left'),'Multi-Krum':(23.4,9.45,'left')}
for _,r in d.iterrows():
    if r.rule not in lab: continue
    x0,y0,x1,y1=r.clean_binary_fpr,r.clean_binary_fnr,r.attacked_binary_fpr,r.attacked_binary_fnr
    ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',lw=0.8,color='0.25',shrinkA=3,shrinkB=3,mutation_scale=7))
    ax.plot(x0,y0,'o',ms=4,mfc='white',mec='black',mew=0.7,zorder=3)
    ax.plot(x1,y1,'o',ms=4,mfc='black',mec='white',mew=0.6,zorder=3)
    tx,ty,ha=lab[r.rule]
    ax.annotate(r.rule,xy=(x0,y0),xytext=(tx,ty),ha=ha,va='center',fontsize=6.8,
                arrowprops=dict(arrowstyle='-',lw=0.4,color='0.55',shrinkA=1,shrinkB=3))
c=d[d.rule=='Centralized'].iloc[0]
ax.plot(c.clean_binary_fpr,c.clean_binary_fnr,'s',ms=3.8,mfc='0.6',mec='black',mew=0.5)
ax.text(c.clean_binary_fpr-0.4,c.clean_binary_fnr,'Centralized (clean)',ha='right',va='center',fontsize=6.8,color='0.3')
ax.set_xlabel('False alarms: benign flagged as attack (%)'); ax.set_ylabel('Missed attacks (%)')
ax.set_xlim(14.5,29); ax.set_ylim(5.8,13.8)
ax.grid(color='0.88',lw=0.4); ax.set_axisbelow(True)
for s in ('top','right'): ax.spines[s].set_visible(False)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([],[],marker='o',ls='',ms=4,mfc='white',mec='black',label='clean'),
                   Line2D([],[],marker='o',ls='',ms=4,mfc='black',mec='black',label='attacked')],
          loc='upper right',frameon=False,fontsize=6.8,handletextpad=0.2,borderaxespad=0.2)
fig.tight_layout(pad=0.3); fig.savefig('tradeoff_test.pdf'); fig.savefig('tradeoff_test.png',dpi=300)
