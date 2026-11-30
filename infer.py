import argparse,json
from pathlib import Path
import numpy as np
import torch
from train import Student, T

def load_packed(root):
    root=Path(root);meta=json.loads((root/'trit-manifest.json').read_text());state={}
    with np.load(root/'student-trit.npz',allow_pickle=False) as arr:
        for name,s in meta.items():
            a=arr[name]
            if s['format']=='trit5':
                assert (a<=242).all()
                q=((a[:,None].astype(np.int32)//np.array([1,3,9,27,81]))%3-1).reshape(-1)[:s['n']]
                a=(q.astype(np.float32)*np.float32(s['scale'])).reshape(s['shape'])
            state[name]=torch.from_numpy(a.copy())
    m=Student().float();m.load_state_dict(state,strict=True);return m.eval()
@torch.no_grad()
def generate(m,ids,count=64):
    ids=list(ids)
    if ids and ids[-1]==284:ids.pop()
    if not ids:ids=[283]
    for _ in range(count):
        logits=m(torch.tensor([ids[-T:]],dtype=torch.long))[0,-1].clone();logits[[283,285]]=-float('inf');n=int(logits.argmax());ids.append(n)
        if n==284:break
    return ids
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='artifacts');p.add_argument('--mode',choices=['fp32','trit'],default='trit');p.add_argument('--ids',default='[283]');p.add_argument('--count',type=int,default=64);a=p.parse_args();torch.set_num_threads(4)
    if a.mode=='trit':m=load_packed(a.root)
    else:m=Student().float();m.load_state_dict(torch.load(Path(a.root)/'student-fp32.pt',weights_only=True,map_location='cpu'));m.eval()
    print(json.dumps(generate(m,json.loads(a.ids),a.count)))
