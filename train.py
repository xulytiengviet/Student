import argparse,json,math,random,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
V,D,L,H,T,FF=286,96,4,4,256,256
class Linear(nn.Linear):
    ternary=False
    def forward(self,x):
        w=self.weight
        if self.ternary:
            s=w.detach().abs().mean().clamp_min(1e-8);q=(w/s).round().clamp(-1,1)*s;w=w+(q-w).detach()
        return F.linear(x,w)
class Block(nn.Module):
    def __init__(self):
        super().__init__();self.n1=nn.RMSNorm(D);self.n2=nn.RMSNorm(D);self.qkv=Linear(D,3*D,bias=False);self.o=Linear(D,D,bias=False);self.up=Linear(D,FF,bias=False);self.down=Linear(FF,D,bias=False)
    def forward(self,x):
        b,t,d=x.shape;q,k,v=self.qkv(self.n1(x)).view(b,t,3,H,D//H).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,d);x=x+self.o(y);return x+self.down(F.gelu(self.up(self.n2(x))))
class Student(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(V,D);self.pos=nn.Embedding(T,D);self.layers=nn.Sequential(*(Block() for _ in range(L)));self.norm=nn.RMSNorm(D);self.apply(self.init)
    @staticmethod
    def init(m):
        if isinstance(m,(nn.Embedding,nn.Linear)):nn.init.normal_(m.weight,std=.02)
    def forward(self,x):return F.linear(self.norm(self.layers(self.emb(x)+self.pos(torch.arange(x.size(1),device=x.device)))),self.emb.weight)
    def trit(self,enabled):
        for m in self.modules():
            if isinstance(m,Linear):m.ternary=enabled

def windows(rows):return [torch.tensor(r[i:i+T+1],dtype=torch.long) for r in rows for i in range(0,len(r)-1,T)]
def batch(rows,device):
    a=nn.utils.rnn.pad_sequence(rows,batch_first=True,padding_value=285).to(device);return a[:,:-1],a[:,1:]
@torch.no_grad()
def evaluate(m,rows,device,b=16):
    m.eval();loss=n=0
    for i in range(0,len(rows),b):
        x,y=batch(rows[i:i+b],device);loss+=F.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=285,reduction='sum').item();n+=int((y!=285).sum())
    m.train();return {'nll':loss/n,'perplexity':math.exp(loss/n),'target_tokens':n}
def export(m,out):
    import numpy as np
    obj={};meta={}
    for name,w in m.state_dict().items():
        w=w.cpu().float();module=name.rsplit('.',1)[0]
        if isinstance(m.get_submodule(module),Linear):
            s=w.abs().mean().clamp_min(1e-8);q=(w/s).round().clamp(-1,1).to(torch.int8).numpy().reshape(-1)+1;n=len(q);q=np.pad(q,(0,(-n)%5)).reshape(-1,5).astype(np.uint16);obj[name]=(q*np.array([1,3,9,27,81],dtype=np.uint16)).sum(1).astype(np.uint8);meta[name]={'shape':list(w.shape),'n':n,'scale':float(s),'format':'trit5'}
        else:obj[name]=w.numpy();meta[name]={'format':'fp32','shape':list(w.shape)}
    np.savez(out/'student-trit.npz',**obj);(out/'trit-manifest.json').write_text(json.dumps(meta,indent=2));return sum(v.nbytes for v in obj.values())
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/prepared');p.add_argument('--out',default='artifacts');p.add_argument('--steps',type=int,default=300);p.add_argument('--qat-steps',type=int,default=100);p.add_argument('--batch',type=int,default=8);p.add_argument('--seed',type=int,default=42);a=p.parse_args();assert min(a.steps,a.qat_steps,a.batch)>0
    torch.set_num_threads(4);torch.manual_seed(a.seed);random.seed(a.seed);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;device='cuda' if torch.cuda.is_available() else 'cpu';out=Path(a.out);out.mkdir(parents=True,exist_ok=True);root=Path(a.data);data={s:windows(json.loads((root/(s+'.json')).read_text())) for s in ('train','dev','test')};assert all(data.values());m=Student().float().to(device);n=sum(v.numel() for v in m.parameters());assert n<500000
    metrics={'parameters':n,'context':T,'vocab':V,'device':device,'seed':a.seed,'steps':a.steps,'qat_steps':a.qat_steps,'batch':a.batch,'data_audit':json.loads((root/'audit.json').read_text()),'initial_dev':evaluate(m,data['dev'],device)};start=time.time()
    for qat,steps in [(False,a.steps),(True,a.qat_steps)]:
        m.trit(qat);opt=torch.optim.AdamW(m.parameters(),lr=3e-4 if not qat else 1e-4)
        for step in range(steps):
            x,y=batch(random.choices(data['train'],k=a.batch),device);opt.zero_grad();loss=F.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=285);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
        key='trit' if qat else 'fp32';metrics[key]={'dev':evaluate(m,data['dev'],device),'test':evaluate(m,data['test'],device)};torch.save({k:v.detach().cpu() for k,v in m.state_dict().items()},out/f'student-{key}.pt');print(key,metrics[key],flush=True)
    metrics['trit_payload_bytes']=export(m,out);metrics['seconds']=time.time()-start;(out/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
