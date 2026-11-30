import argparse,collections,json,random,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from train import Student,export,windows,batch,evaluate
from infer import load_packed

def supervised(rows):
    xs=[];ys=[]
    for r in rows:
        seq=r['x']+r['y'];xs.append(torch.tensor(seq[:-1]));ys.append(torch.tensor([285]*(len(r['x'])-1)+r['y']))
    return nn.utils.rnn.pad_sequence(xs,batch_first=True,padding_value=285),nn.utils.rnn.pad_sequence(ys,batch_first=True,padding_value=285)
@torch.no_grad()
def score(m,rows):
    m.eval();counts=collections.defaultdict(lambda:[0,0]);groups=collections.defaultdict(list)
    for r in rows:groups[len(r['x'])].append(r)
    for group in groups.values():
        for i in range(0,len(group),64):
            rr=group[i:i+64];x=torch.tensor([r['x'] for r in rr]);gen=[]
            for _ in range(6):
                logits=m(x)[:,-1,:];logits[:,[283,285]]=-float('inf');n=logits.argmax(-1);gen.append(n);x=torch.cat([x,n[:,None]],1)
            for r,g in zip(rr,torch.stack(gen,dim=1).tolist()):
                ok=284 in g and g[:g.index(284)+1]==r['y'];counts[r['op']][0]+=int(ok);counts[r['op']][1]+=1
    m.train();return {**{k:{'correct':a,'n':b} for k,(a,b) in counts.items()},'all':{'correct':sum(v[0] for v in counts.values()),'n':sum(v[1] for v in counts.values())}}
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--replay',required=True);p.add_argument('--out',default='artifacts');p.add_argument('--steps',type=int,default=450);p.add_argument('--qat',type=int,default=150);a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(43);rng=random.Random(43);data=json.loads(Path(a.data).read_text());out=Path(a.out);out.mkdir(exist_ok=True,parents=True);m=Student().float();m.load_state_dict(torch.load(a.checkpoint,weights_only=True,map_location='cpu'));assert sum(p.numel() for p in m.parameters())==396960
    byop=collections.defaultdict(list)
    for r in data['train']:byop[r['op']].append(r)
    pools={op:{v:[r for r in rows if r['expected']==v] for v in (True,False)} for op,rows in byop.items()};replay=windows(json.loads((Path(a.replay)/'train.json').read_text()));dev=windows(json.loads((Path(a.replay)/'dev.json').read_text()));ops=list(pools)
    def sample():
        pool=pools[rng.choice(ops)];return rng.choice(pool[rng.choice([k for k,v in pool.items() if v])])
    def measure():return {s:score(m,data[s]) for s in ('dev','test','ood')}|{'ud_dev':evaluate(m,dev,'cpu')}
    start=time.time();report={'params':396960,'context':256,'seed':43,'steps':a.steps,'qat_steps':a.qat,'counts':{k:len(v) for k,v in data.items()},'baseline':measure()};print('baseline',report['baseline'],flush=True)
    for mode,steps,lr in [('fp32',a.steps,0.0005),('trit',a.qat,0.0002)]:
        if steps==0:continue
        m.trit(mode=='trit');m.train();opt=torch.optim.AdamW(m.parameters(),lr=lr)
        for step in range(steps):
            x,y=supervised([sample() for _ in range(24)]);opt.zero_grad();loss=F.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=285)
            if step%4==0:
                rx,ry=batch(rng.choices(replay,k=4),'cpu');loss=loss+0.15*F.cross_entropy(m(rx).flatten(0,1),ry.flatten(),ignore_index=285)
            loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
            if (step+1)%100==0:print(mode,step+1,float(loss.detach()),flush=True)
        report[mode]=measure();torch.save(m.state_dict(),out/f'student-{mode}.pt');print(mode,report[mode],flush=True)
    if a.qat==0:
        (out/'reasoning-metrics.json').write_text(json.dumps(report,indent=2));return
    report['trit_payload_bytes']=export(m,out);packed=load_packed(out);m.eval();x=torch.randint(0,283,(2,256));report['packed_max_abs_logit_error']=float((m(x)-packed(x)).abs().max().detach());report['seconds']=time.time()-start;(out/'reasoning-metrics.json').write_text(json.dumps(report,indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
