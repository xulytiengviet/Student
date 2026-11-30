import ast,collections,json,random,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from train import Student,export,windows,batch,evaluate
from infer import load_packed
from reasoner import supervised,score

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data',default='data.json');p.add_argument('--replay',required=True);p.add_argument('--out',default='artifacts');p.add_argument('--log',default='run.log');p.add_argument('--steps',type=int,default=100);a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(44);rng=random.Random(44);data=json.loads(Path(a.data).read_text());out=Path(a.out);m=Student().float();m.load_state_dict(torch.load(out/'student-fp32.pt',weights_only=True,map_location='cpu'));m.trit(True);m.train();pools=collections.defaultdict(list)
    for r in data['train']:pools[(r['op'],r['expected'])].append(r)
    ops=sorted(pools);replay=windows(json.loads((Path(a.replay)/'train.json').read_text()));dev=windows(json.loads((Path(a.replay)/'dev.json').read_text()));opt=torch.optim.AdamW(m.parameters(),lr=0.0002)
    start=time.time()
    for step in range(a.steps):
        x,y=supervised([rng.choice(pools[rng.choice(ops)]) for _ in range(24)]);opt.zero_grad();loss=F.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=285)
        if step%4==0:
            rx,ry=batch(rng.choices(replay,k=4),'cpu');loss=loss+0.15*F.cross_entropy(m(rx).flatten(0,1),ry.flatten(),ignore_index=285)
        loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    report={'params':396960,'context':256,'seed':43,'qat_seed':44,'steps':450,'qat_steps':a.steps,'counts':{k:len(v) for k,v in data.items()}}
    for line in Path(a.log).read_text().splitlines():
        for key in ('baseline','fp32'):
            if line.startswith(key+' {'):report[key]=ast.literal_eval(line[len(key)+1:])
    report['trit']={s:score(m,data[s]) for s in ('dev','test','ood')}|{'ud_dev':evaluate(m,dev,'cpu')};torch.save(m.state_dict(),out/'student-trit.pt');report['trit_payload_bytes']=export(m,out);packed=load_packed(out);m.eval();x=torch.randint(0,283,(2,256));report['packed_max_abs_logit_error']=float((m(x)-packed(x)).abs().max().detach());report['qat_seconds']=time.time()-start;report['note']='First QAT attempt interrupted; restarted from FP32 checkpoint with seed 44. OOD boolean examples reuse expressions with different prompt; numeric OOD uses unseen ranges.';(out/'reasoning-metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
