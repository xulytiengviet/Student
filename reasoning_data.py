import hashlib,json

def answer(op,a,b,c):
    return {'lt':a<b,'eq':a==b,'even':a%2==0,'and':bool(a and b),'or':bool(a or b),'xor':bool(a^b),'nested':bool((a or b) and c)}[op]
def records():
    out={s:[] for s in ('train','dev','test','ood')}
    def add(op,a,b=0,c=0,split=None,variant=0):
        key=f'{op}:{a}:{b}:{c}'
        if split is None:
            h=int(hashlib.sha256(key.encode()).hexdigest(),16)%10;split='train' if h<8 else 'dev' if h==8 else 'test'
        v=answer(op,a,b,c);p={'lt':f'{a} < {b}','eq':f'{a} = {b}','even':f'{a} chia hết cho 2','and':f'{a} AND {b}','or':f'{a} OR {b}','xor':f'{a} XOR {b}','nested':f'({a} OR {b}) AND {c}'}[op]
        prompt=('kiểm tra: '+p+'\nkết luận: ') if variant==0 else ('mệnh đề: '+p+'\nđáp án: ')
        out[split].append(dict(id=key,op=op,args=[a,b,c],prompt=prompt,answer='đúng' if v else 'sai',expected=v,source='executable-teacher-v1'))
    for a in range(20):
        for b in range(20):add('lt',a,b);add('eq',a,b)
    for a in range(100):add('even',a,split='train' if a<80 else 'dev' if a<90 else 'test')
    for op in ('and','or','xor','nested'):
        for a in range(2):
            for b in range(2):
                for c in range(2) if op=='nested' else [0]:add(op,a,b,c,split='train');add(op,a,b,c,split='ood',variant=1)
    for a in range(20,30):
        add('even',a+100,split='ood',variant=1)
        for b in range(20,30):add('lt',a,b,split='ood',variant=1);add('eq',a,b,split='ood',variant=1)
    return out
if __name__=='__main__':print(json.dumps(records(),ensure_ascii=False))
