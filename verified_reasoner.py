"""Typed predicates; neural result is never silently replaced by symbolic result."""
import argparse,json,subprocess
from pathlib import Path
import torch
from train import Student
from infer import load_packed,generate
ROOT=Path(__file__).resolve().parent
OPS={'lt':2,'eq':2,'even':1,'and':2,'or':2,'xor':2,'nested':3}
def predicate(op,args):
    if op not in OPS or not isinstance(args,list) or len(args)!=OPS[op] or any(type(a) is not int or not 0<=a<=9999 for a in args):raise ValueError('unsupported typed predicate')
    if op in ('and','or','xor','nested') and any(a not in (0,1) for a in args):raise ValueError('boolean operands must be 0/1')
    a=args[0];b=args[1] if len(args)>1 else 0;c=args[2] if len(args)>2 else 0
    if op=='lt':return a<b,f'{a} < {b}'
    if op=='eq':return a==b,f'{a} = {b}'
    if op=='even':return a%2==0,f'{a} chia hết cho 2'
    if op=='and':return bool(a and b),f'{a} AND {b}'
    if op=='or':return bool(a or b),f'{a} OR {b}'
    if op=='xor':return bool(a^b),f'{a} XOR {b}'
    return bool((a or b) and c),f'({a} OR {b}) AND {c}'
def decide(predicted,expected,fallback=False):
    if predicted==expected:return 'verified_neural',expected
    return ('symbolic_fallback',expected) if fallback else ('rejected',None)
def codec(payload):
    js="const {encode}=require('./prepare.cjs');const x=JSON.parse(require('fs').readFileSync(0,'utf8'));console.log(JSON.stringify(x.map(s=>encode(s).ids)))"
    return json.loads(subprocess.run(['node','-e',js],cwd=ROOT,input=json.dumps(payload),text=True,capture_output=True,check=True).stdout)
def solve(m,op,args,fallback=False):
    expected,expression=predicate(op,args);p=f'kiểm tra: {expression}\nkết luận: ';x,yes,no=codec([p,'đúng','sai']);x=x[:-1];yes=yes[1:];no=no[1:];assert len(x)+6<=256
    result=generate(m,x,6)[len(x):];predicted=True if result==yes else False if result==no else None
    status,value=decide(predicted,expected,fallback)
    return {'ir':{'operation':op,'operands':args},'status':status,'neural_answer':predicted,'neural_token_ids':result,'answer':None if value is None else ('đúng' if value else 'sai'),'answer_cvss':None if value is None else ('dugj' if value else 'sai'),'verification':{'predicate_result':expected}}
def main():
    p=argparse.ArgumentParser();p.add_argument('op',choices=OPS);p.add_argument('args',nargs='+',type=int);p.add_argument('--root',default='artifacts');p.add_argument('--mode',choices=['fp32','trit'],default='trit');p.add_argument('--fallback',action='store_true');a=p.parse_args();torch.set_num_threads(4)
    if a.mode=='trit':m=load_packed(a.root)
    else:m=Student().float();m.load_state_dict(torch.load(Path(a.root)/'student-fp32.pt',weights_only=True,map_location='cpu'));m.eval()
    print(json.dumps(solve(m,a.op,a.args,a.fallback),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
