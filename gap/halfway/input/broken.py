import data2,sys,time; from net import *; import clf_lib as C
torch.set_num_threads(2)
class Clf3(C.Clf):
    def __init__(s,k=3,c=16): super().__init__(c); s.o=nn.Linear(32*16,k)
def damage(X,g):
    n=len(X); out=X.clone(); kind=torch.randint(0,4,(n,),generator=g); yy,xx=torch.meshgrid(torch.arange(H)+.5,torch.arange(H)+.5,indexing='ij')
    for i in range(n):
        k=int(kind[i]); im=X[i,0]
        if k==0: out[i,0]=-1.
        elif k==1: # cut away one side of the object through a random line near its center of mass
            m=(im+1)/2; M=m.sum()+1e-6; cx=(m*xx).sum()/M; cy=(m*yy).sum()/M; th=torch.rand(1,generator=g)*6.2832; off=(torch.rand(1,generator=g)*2-1)*1.5
            keep=((xx-cx)*torch.cos(th)+(yy-cy)*torch.sin(th))<off; out[i,0]=torch.where(keep,im,torch.tensor(-1.))
        elif k==2: j=int(torch.randint(0,n,(1,),generator=g)); out[i,0]=torch.maximum(im,X[j,0]) # two objects
        else: a=.15+.5*torch.rand(1,generator=g); out[i,0]=a*im-(1-a)  # faded
    return out
def train3(name,seed,steps=1500,bs=128,broken=True):
    torch.manual_seed(50+seed); g=torch.Generator().manual_seed(900+seed); X,c,z=dataset(name,5000,seed+7); X=torch.tensor(X)[:,None]; c=torch.tensor(c)
    if broken: X=torch.cat([X,damage(X,g)]); c=torch.cat([c,torch.full((5000,),2)])
    n=Clf3(3 if broken else 2); o=torch.optim.AdamW(n.parameters(),2e-3,weight_decay=.05)
    for k in range(steps):
        i=torch.randint(0,len(X),(bs,)); s=torch.exp(torch.randn(bs)*1.4-.3).clamp(.02,20); x=(X[i]+s[:,None,None,None]*torch.randn(bs,1,H,H))/(s[:,None,None,None]**2+SD**2)**.5
        l=F.cross_entropy(n(x,torch.log(s)/4),c[i]);o.zero_grad();l.backward();o.step()
    return n
def sample_cg(net,cl,n,lam,seed=0,steps=100,smax=12,smin=.02,eta=1.):
    torch.manual_seed(seed); a=torch.linspace(0,1,steps);r=7;sig=((smax**(1/r)+a*(smin**(1/r)-smax**(1/r)))**r).tolist()+[0.]; x=torch.randn(n,1,H,H)*smax
    for k in range(steps):
        s,s2=sig[k],sig[k+1]; S=torch.full((n,),s)
        with torch.no_grad(): d=den(net,x,S,torch.full((n,),2))
        xx=x.clone().requires_grad_(); lp=sum(F.log_softmax(m(xx/(s*s+SD**2)**.5,torch.log(S)/4),1)[:,:2].sum() for m in cl)/len(cl); g=torch.autograd.grad(lp,xx)[0]
        d=(d+lam*s*s*g).clamp(-1.3,1.3)
        su=min(s2,eta*(s2**2*(s**2-s2**2)/s**2)**.5) if s2>0 else 0; sd=(s2**2-su**2)**.5; x=d+(x-d)/s*sd+su*torch.randn_like(x)
    return x[:,0].detach().numpy()
if __name__=='__main__':
    for name in sys.argv[1].split(','):
        net=UNet(); net.load_state_dict(torch.load(f'net_{name}_0.pt')); lib=library(name)
        for br in (False,True):
            t=time.time(); cl=[train3(name,k,broken=br) for k in range(3)]; out=[]
            for lam in (1,3,10,30):
                x=sample_cg(net,cl,120,lam,seed=3); np.save(f'br_{name}_{int(br)}_{lam}.npy',x); zh,e,ok=judge(x,lib,.06); mid=ok&(zh>.25)&(zh<.75); out.append(f'{lam}: valid {100*ok.mean():.0f} mid {100*mid.mean():.0f}')
            print(f'{name:12s} {"+broken class" if br else "plain 2-class"} [{time.time()-t:.0f}s] | '+' | '.join(out),flush=True)
