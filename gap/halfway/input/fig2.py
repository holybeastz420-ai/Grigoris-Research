import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, data2; from data import *; import data
rows=[('position',10,'Position\n"halfway between\nleft and right"'),('orientation',10,'Rotation\n"halfway between\nflat and upright"')]
fig,ax=plt.subplots(4,10,figsize=(13.6,5.9),gridspec_kw=dict(width_ratios=[1,1,1,1.75]+[1]*6,wspace=.07,hspace=.16))
for a in ax.flat: a.set_xticks([]);a.set_yticks([]);[s.set_visible(False) for s in a.spines.values()]
for r,(n,l,t) in enumerate(rows):
    lib=library(n)
    for b in (0,1):
        i=2*r+b; x=np.load(f'br_{n}_{b}_{l}.npy'); zh,e,ok=judge(x,lib,.06); f=100*(ok&(zh>.25)&(zh<.75)).mean(); print(n,b,f)
        for k in range(6): ax[i,4+k].imshow(x[k],cmap='gray',vmin=-1,vmax=1)
        ax[i,4].set_ylabel(('Original guide' if b==0 else 'Guide also taught\nwhat "broken" is')+f'\n{f:.0f}% correct',fontsize=10,rotation=0,ha='right',va='center',labelpad=6)
    for k,z in enumerate((.1,.9,.5)): ax[2*r,k].imshow(data.render(n,z,.5,.5),cmap='gray',vmin=-1,vmax=1)
    ax[2*r,0].set_ylabel(t,fontsize=11,rotation=0,ha='right',va='center',labelpad=8)
for k,t in ((0,'Seen'),(1,'Seen'),(2,'Goal')): ax[0,k].set_title(t,fontsize=11)
ax[0,4].set_title('What the model made (first 6 of each batch)',fontsize=11,loc='left')
fig.subplots_adjust(left=.14,right=.99,top=.93,bottom=.02); fig.savefig('halfway-means-undecided.png',dpi=120)
