# Trains a small word-level transformer on TinyStories (V2, CDLA-Sharing-1.0) and exports int8 weights.
import re, collections, json, math, time, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(7); dev='mps' if torch.backends.mps.is_available() else 'cpu'
V,D,H,L,T=2048,128,4,4,48; STEPS=int(sys.argv[1]) if len(sys.argv)>1 else 14000
tok=re.compile(r"[a-z]+(?:'[a-z]+)?|[.,!?\"]")
def norm(s): return s.lower().replace('\u2019',"'").replace('\u2018',"'").replace('\u201c','"').replace('\u201d','"')
def stories(path,limit): 
    t=open(path,encoding='utf8',errors='ignore').read(limit); return [x for x in t.split('<|endoftext|>')[:-1] if x.strip()]
tr,va=stories('data_ts/train.txt',255_000_000),stories('data_ts/valid.txt',12_000_000)
cnt=collections.Counter()
for s in tr[:120000]: cnt.update(tok.findall(norm(s)))
vocab=['<end>','<unknown>']+[w for w,_ in cnt.most_common(V-2)]; ix={w:i for i,w in enumerate(vocab)}
cov=sum(c for w,c in cnt.items() if w in ix)/sum(cnt.values())
def enc(ss):
    out=[]
    for s in ss:
        out.append(0); out.extend(ix.get(w,1) for w in tok.findall(norm(s)))
    return np.array(out,dtype=np.int16)
A,B=enc(tr),enc(va); print('stories',len(tr),'tokens',len(A),'val',len(B),'coverage %.4f'%cov,flush=True)
class Block(nn.Module):
    def __init__(s): super().__init__(); s.n1=nn.LayerNorm(D); s.qkv=nn.Linear(D,3*D); s.o=nn.Linear(D,D); s.n2=nn.LayerNorm(D); s.up=nn.Linear(D,4*D); s.dn=nn.Linear(4*D,D)
    def forward(s,x):
        b,t,_=x.shape; q,k,v=[z.view(b,t,H,D//H).transpose(1,2) for z in s.qkv(s.n1(x)).chunk(3,-1)]
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,D); x=x+s.o(y); return x+s.dn(F.relu(s.up(s.n2(x))))
class LM(nn.Module):
    def __init__(s):
        super().__init__(); s.e=nn.Embedding(V,D); s.p=nn.Embedding(T,D); s.b=nn.ModuleList(Block() for _ in range(L)); s.n=nn.LayerNorm(D)
        for n,p in s.named_parameters():
            if p.dim()>1: nn.init.normal_(p,0,0.02/(math.sqrt(2*L) if n.endswith(('o.weight','dn.weight')) else 1))
    def forward(s,i):
        x=s.e(i)+s.p(torch.arange(i.shape[1],device=i.device))
        for b in s.b: x=b(x)
        return s.n(x)@s.e.weight.T
m=LM().to(dev); print('params',sum(p.numel() for p in m.parameters()),flush=True)
opt=torch.optim.AdamW([{'params':[p for p in m.parameters() if p.dim()>1],'weight_decay':0.05},{'params':[p for p in m.parameters() if p.dim()<2],'weight_decay':0}],lr=2e-3,betas=(.9,.98))
At,Bt=torch.tensor(A.astype(np.int64)),torch.tensor(B.astype(np.int64))
def batch(d,n):
    i=torch.randint(0,len(d)-T-1,(n,)); j=i[:,None]+torch.arange(T+1); z=d[j].to(dev); return z[:,:-1],z[:,1:]
def ev(n=60):
    m.eval(); g=torch.random.get_rng_state(); torch.manual_seed(1)
    with torch.no_grad(): r=sum(F.cross_entropy(m(x).reshape(-1,V),y.reshape(-1)).item() for x,y in (batch(Bt,256) for _ in range(n)))/n
    torch.random.set_rng_state(g); m.train(); return r
def save(st,loss):
    out=bytearray(); spec=[]
    for n,p in m.state_dict().items():
        a=p.detach().cpu().float().numpy(); a2=a.reshape(a.shape[0],-1) if a.ndim>1 else a.reshape(1,-1)
        s=np.abs(a2).max(1)/127+1e-12; q=np.clip(np.round(a2/s[:,None]),-127,127).astype(np.int8)
        spec.append([n,list(a.shape),len(out)]); out+=s.astype('<f4').tobytes()+q.tobytes(); out+=b'\0'*(-len(out)%4)
    open('lm.bin','wb').write(out); json.dump({'vocab':vocab,'D':D,'H':H,'L':L,'T':T,'spec':spec,'steps':st,'valLoss':round(loss,4),'params':sum(p.numel() for p in m.parameters()),'trainTokens':int(len(A)),'coverage':round(cov,4)},open('lm.json','w'))
    torch.save(m.state_dict(),'lm.pt')
t0=time.time()
for st in range(1,STEPS+1):
    lr=2e-3*min(1,st/400)*(0.05+0.95*0.5*(1+math.cos(math.pi*st/STEPS)))
    for g in opt.param_groups: g['lr']=lr
    x,y=batch(At,160); loss=F.cross_entropy(m(x).reshape(-1,V),y.reshape(-1)); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    if st%1000==0 or st==200: v=ev(); save(st,v); print(st,'val %.4f'%v,'perplexity %.1f'%math.exp(v),'%.0fs'%(time.time()-t0),flush=True)
def gen(p,n=30,temp=.7):
    ids=[0]+[ix.get(w,1) for w in tok.findall(p)]
    for _ in range(n):
        with torch.no_grad(): z=m(torch.tensor([ids[-T:]],device=dev))[0,-1]/temp
        z[1]=-1e9; ids.append(torch.multinomial(F.softmax(z,-1),1).item())
    return ' '.join(vocab[i] for i in ids[1:])
m.eval()
for p in ['once upon a time , there was a little girl named','the dog was sad because','tom opened the box and']: print('>',gen(p))
