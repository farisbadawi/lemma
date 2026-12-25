# Trains a small CNN on MNIST with mild shifts, turns and scaling, and exports its weights.
import gzip, json, base64, math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(3)
def rd(f,o): return np.frombuffer(gzip.open('data_mnist/'+f+'.gz').read(),np.uint8,offset=o)
X=torch.tensor(rd('train-images-idx3-ubyte',16).reshape(-1,1,28,28)/255.,dtype=torch.float32); Y=torch.tensor(rd('train-labels-idx1-ubyte',8).astype(np.int64))
Xt=torch.tensor(rd('t10k-images-idx3-ubyte',16).reshape(-1,1,28,28)/255.,dtype=torch.float32); Yt=torch.tensor(rd('t10k-labels-idx1-ubyte',8).astype(np.int64))
print(X.shape,Xt.shape); dev='mps' if torch.backends.mps.is_available() else 'cpu'; X,Y,Xt,Yt=[z.to(dev) for z in (X,Y,Xt,Yt)]
class N(nn.Module):
    def __init__(s): super().__init__(); s.c1=nn.Conv2d(1,8,5,padding=2); s.c2=nn.Conv2d(8,16,5,padding=2); s.f=nn.Linear(16*49,10)
    def forward(s,x): x=F.max_pool2d(F.relu(s.c1(x)),2); x=F.max_pool2d(F.relu(s.c2(x)),2); return s.f(x.flatten(1))
m=N().to(dev); EP=24; B=256; opt=torch.optim.AdamW(m.parameters(),lr=3e-3,weight_decay=1e-2); S=EP*(len(X)//B); sch=torch.optim.lr_scheduler.OneCycleLR(opt,6e-3,total_steps=S)
def aug(x):
    n=len(x); a=(torch.rand(n,device=dev)-.5)*.5; s=1+(torch.rand(n,device=dev)-.5)*.3; t=(torch.rand(n,2,device=dev)-.5)*.28; c,d=torch.cos(a)*s,torch.sin(a)*s
    return F.grid_sample(x,F.affine_grid(torch.stack([torch.stack([c,-d,t[:,0]],1),torch.stack([d,c,t[:,1]],1)],1),x.shape,align_corners=False),align_corners=False)
t0=time.time()
for e in range(EP):
    p=torch.randperm(len(X),device=dev)
    for i in range(0,len(X)-B+1,B):
        j=p[i:i+B]; l=F.cross_entropy(m(aug(X[j])),Y[j]); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    if e%6==5:
        with torch.no_grad(): print(e+1,'test acc %.4f'%(m(Xt).argmax(1)==Yt).float().mean().item(),'%.0fs'%(time.time()-t0),flush=True)
with torch.no_grad(): P=m(Xt).argmax(1); acc=(P==Yt).float().mean().item()
w={n:{'shape':list(p.shape),'b64':base64.b64encode(p.detach().cpu().numpy().astype('<f4').tobytes()).decode()} for n,p in m.state_dict().items()}
ex=[(Xt[i,0]*255).round().byte().cpu().numpy() for i in [int((Yt==k).nonzero()[3]) for k in range(10)]]
json.dump({'acc':round(acc,4),'params':sum(p.numel() for p in m.parameters()),'weights':w,'examples':[base64.b64encode(z.tobytes()).decode() for z in ex]},open('digits.json','w'))
i=int((Yt==0).nonzero()[3]); print('check logits',m(Xt[i:i+1]).detach().cpu().numpy().round(4).tolist())
