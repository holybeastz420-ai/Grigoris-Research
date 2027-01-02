import data2; from broken import *; import data
torch.manual_seed(0); rng=np.random.default_rng(3)
def score(cl,X,s,rep=6):
    X=torch.tensor(np.asarray(X,dtype='f4'))[:,None].repeat(rep,1,1,1); x=(X+s*torch.randn_like(X))/(s*s+SD**2)**.5
    with torch.no_grad(): L=sum(F.log_softmax(m(x,torch.full((len(X),),float(np.log(s)))/4),1)[:,:2].sum(1) for m in cl)/len(cl)
    return L.median().item()
for name in ('position','orientation','length'):
    cl=[train3(name,k,broken=True) for k in range(3)]; lam=10
    R=lambda lo,hi:[data.render(name,z,rng.random(),rng.random()) for z in rng.uniform(lo,hi,96)]
    sets={'real in-between':R(.42,.58),'seen extreme':R(0,.15)+R(.85,1),'blank':[-np.ones((H,H))]*96,'what guidance made':np.load(f'br_{name}_1_{lam}.npy')}
    print(name,'  reward = log p(A)+log p(B), higher is better, best possible -1.39')
    for s in (.1,.5,1.,2.): print(f'   noise {s}: '+' | '.join(f'{k} {score(cl,v,s):6.2f}' for k,v in sets.items()))
# what do the failed rotation images look like? free angle+length fit
L=[];T=[]
for th in np.linspace(-15,105,25):
    for ln in np.linspace(3,13,11):
        for a in np.linspace(-2,2,7):
            for b in np.linspace(-2,2,7): L.append(2*down(bar(8+a,8+b,ln,2.5,np.deg2rad(th))*1.)-1);T.append((th,ln))
L=np.stack(L).astype('f4').reshape(len(L),-1);T=np.array(T)
for lam in (3,10,30):
    q,e,ok=judge(np.load(f'br_orientation_1_{lam}.npy'),(L,T),.06); print('rotation weight',lam,'clean bar of any length/angle %.2f'%ok.mean(),'| in-between angle among clean %.2f'%(((q[:,0]>25)&(q[:,0]<65))[ok].mean() if ok.any() else 0),'| median length',np.median(q[ok,1]) if ok.any() else None)
ch=' .:-=+*#%@'
for n,l in (('orientation',10),('position',30)):
    x=np.load(f'br_{n}_1_{l}.npy')[:6]; print(n,'weight',l)
    for r in range(16): print('  |  '.join(''.join(ch[int(np.clip((v+1)/2*9.99,0,9))] for v in im[r]) for im in x))
