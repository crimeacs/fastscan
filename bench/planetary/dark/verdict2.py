import json,re,collections as C
d=json.load(open('nb.json'));P,R=d['pick'],d['R'];S={k['Cluster ID']:k for k in json.load(open('sides.json'))};I=json.load(open('islands.json'))
strict=re.compile(r'integrase|transpos|recombinase|relaxase|conjug|mobili[sz]|plasmid|phage|capsid|terminase|portal protein|tail (fiber|protein|tube|sheath)|type IV secretion|T4SS|VirB|VirD4|excisionase|resolvase|\bIS\d|insertion (sequence|element)|Tra[A-Z]\b|TraG|TraM|TcpE|MobA|Rep(A|B|L)?\b.*(replication|protein)|replication initiat|anti-restriction|ArdC|ParA|ParB|partition|toxin',re.I)
out={}
for c,sides in P.items():
    rows=[(p,s,R[a]) for p,l in sides.items() for s,a in l]
    hit=[bool(any(strict.search(x) for x in r['near']) or r.get('plasmid')) for _,_,r in rows]
    k=S[c]; real=[p for p in k['species'] if p not in('Virus','?')]
    v='mobile DNA' if sum(hit)>=max(2,.5*len(rows)) else 'mixed' if sum(hit) else 'no mobile sign'
    out[c]=dict(verdict=v,mobile=sum(hit),members=len(rows),island=I[c],length=k['Length'],species={p:len(s) for p,s in k['species'].items()})
    print(v.ljust(15),c,'len',k['Length'],f'{sum(hit)}/{len(rows)}','isl',I[c][-6:],{p[:9]:len(s) for p,s in k['species'].items()})
print(C.Counter(o['verdict'] for o in out.values())); json.dump(out,open('verdict.json','w'))
for c,o in out.items():
    if o['verdict']=='mobile DNA': continue
    print('\n##',c,o['verdict'],S[c]['Reference sequence'][:60])
    for p,l in P[c].items():
        for s,a in l:
            r=R[a]; print('  ',p[:9],s[:24],a,'|',r.get('len'),'|',' ; '.join(('>>' if i==r['at'] else '')+x[:30] for i,x in enumerate(r['near']))[:400])
