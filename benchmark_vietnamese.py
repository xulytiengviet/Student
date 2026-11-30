"""Diagnostic single-syllable restoration / deletion repair; gold left context, oracle target span."""
import argparse, collections, json, os, random, re, subprocess, time, unicodedata as U
from pathlib import Path
import torch
from train import Student
from infer import load_packed

def strip(s): return ''.join(c for c in U.normalize('NFD',s.lower().replace('đ','d')) if U.category(c)!='Mn')
def words(s): return list(re.finditer(r'[^\W\d_]+',s,re.UNICODE))
def eligible(r): return r.get('source_family')=='UD_Vietnamese-VTB' and r.get('license')=='CC BY-SA 4.0' and r.get('license_review_status')=='CLEAR_REUSE_WITH_ATTRIBUTION_SHAREALIKE_REQUIRED'
def codec(ss):
    js="const {encode}=require('./prepare.cjs');const s=JSON.parse(require('fs').readFileSync(0,'utf8'));console.log(JSON.stringify(s.map(x=>encode(x).ids)))"
    return json.loads(subprocess.run(['node','-e',js],input=json.dumps(ss),text=True,check=True,capture_output=True).stdout)
@torch.no_grad()
def rank(m,prefix,cs,enc):
    seqs=[enc[c+' '][1:-1] for c in cs]; prefix=prefix[-(256-max(map(len,seqs))):];x=[prefix+s[:-1] for s in seqs];lens=[len(s) for s in x];z=torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in x],batch_first=True,padding_value=285);y=m(z).log_softmax(-1);p=len(prefix)-1
    return cs[max(range(len(cs)),key=lambda i:float(y[i,p:p+len(seqs[i]),:].gather(1,torch.tensor(seqs[i])[:,None]).mean()))]
def main():
    p=argparse.ArgumentParser();p.add_argument('corpus');p.add_argument('--root',default='artifacts');p.add_argument('--limit',type=int,default=200);p.add_argument('--out',default='vietnamese-diagnostic.json');a=p.parse_args();torch.set_num_threads(4);rng=random.Random(2026)
    rows=[r for line in open(a.corpus,encoding='utf8') if eligible(r:=json.loads(line))];seen=set();splits=collections.defaultdict(list)
    for sp in ('test','dev','train'):
        for r in rows:
            if r['source_split']!=sp:continue
            key=re.sub(r'\s+',' ',U.normalize('NFC',r['text']).strip()).lower()
            if key in seen:continue
            seen.add(key);splits[sp].append(r['text'])
    freq=collections.Counter(w.group() for s in splits['train'] for w in words(s) if w.group().islower());accent=collections.defaultdict(set);delet=collections.defaultdict(set)
    for w in freq:
        accent[strip(w)].add(w)
        if len(w)>=3 and strip(w)!=w:
            for i in range(len(w)):delet[w[:i]+w[i+1:]].add(w)
    cases=collections.defaultdict(list);tests=list(splits['test']);rng.shuffle(tests)
    for s in tests:
        for task in ('accent','deletion'):
            if len(cases[task])>=a.limit:continue
            opts=[]
            for w in words(s):
                t=w.group()
                if not t.islower() or strip(t)==t or len(t)<3:continue
                if task=='accent':opts.append((w,strip(t)))
                else:opts.append((w,t[:(i:=rng.randrange(len(t)))]+t[i+1:]))
            if opts:
                w,noisy=rng.choice(opts);cs=sorted((accent if task=='accent' else delet).get(noisy,set()),key=lambda x:(-freq[x],x))[:16];cases[task].append((s[:w.start()],w.group(),noisy,cs))
    ss=list(dict.fromkeys([p for rs in cases.values() for p,t,n,c in rs]+[w+' ' for rs in cases.values() for p,t,n,cs in rs for w in cs]));enc=dict(zip(ss,codec(ss)));models={};m=Student().float();m.load_state_dict(torch.load(Path(a.root)/'student-fp32.pt',weights_only=True,map_location='cpu'));models['fp32']=m.eval();models['trit']=load_packed(a.root);report={'protocol':'one synthetic corrupted lowercase accented syllable per held-out sentence; gold left prefix; oracle target span; train-only candidates, top 16 by count; not end-to-end; no foreign-language detection measured','split_counts':{k:len(v) for k,v in splits.items()},'seed':2026,'tasks':{}}
    for task,rs in cases.items():
        q={'n':len(rs),'candidate_contains_gold':sum(t in cs for p,t,n,cs in rs),'frequency_correct':sum((cs[0] if cs else n)==t for p,t,n,cs in rs),'no_candidates':sum(not cs for p,t,n,cs in rs),'ambiguous':sum(len(cs)>1 for p,t,n,cs in rs)}
        for key,m in models.items():
            start=time.perf_counter();q[key+'_correct']=sum((rank(m,enc[p][:-1],cs,enc) if cs else n)==t for p,t,n,cs in rs);q[key+'_rank_ms_per_case']=1000*(time.perf_counter()-start)/len(rs)
        report['tasks'][task]=q
    Path(a.out).write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
