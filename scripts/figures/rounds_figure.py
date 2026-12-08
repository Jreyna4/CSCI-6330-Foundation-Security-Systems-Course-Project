import json,glob,numpy as np,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':7.5,'axes.linewidth':0.6})
R='results_final/'
def load(exp,key):
    a=[[h[key]*100 for h in json.load(open(f))['history']] for f in sorted(glob.glob(R+exp+'/seed_*.json'))]
    return np.array(a)
fig,axs=plt.subplots(1,2,figsize=(3.45,1.75))
for ax,key,title in zip(axs,['val_macro_f1','val_binary_fnr'],['Macro F1 (%)','Missed attacks (%)']):
    for exp,st,lab in [('fedavg_noniid','-','clean'),('fedavg_noniid_poisoned','--','attacked')]:
        a=load(exp,key); r=np.arange(1,a.shape[1]+1); m=a.mean(0)
        ax.fill_between(r,a.min(0),a.max(0),color='0.85' if st=='-' else '0.7',lw=0,alpha=0.7)
        ax.plot(r,m,st,color='black',lw=1.1,label=lab)
    ax.set_title(title,fontsize=7.5,pad=3); ax.set_xlabel('Round'); ax.set_xlim(1,30)
    ax.grid(color='0.9',lw=0.4); ax.set_axisbelow(True)
    for s in ('top','right'): ax.spines[s].set_visible(False)
axs[0].set_ylim(45,75); axs[1].set_ylim(0,30)
axs[1].legend(frameon=False,fontsize=6.8,loc='upper right',handlelength=1.8)
fig.tight_layout(pad=0.3,w_pad=1.0); fig.savefig('rounds_fedavg.pdf'); fig.savefig('rounds_fedavg.png',dpi=300)
for exp in ['fedavg_noniid','fedavg_noniid_poisoned']:
    print(exp,load(exp,'val_binary_fnr').mean(0)[[0,4,9,19,29]].round(1),load(exp,'val_macro_f1').mean(0)[[0,4,9,29]].round(1))
