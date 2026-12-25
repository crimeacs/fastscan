import json,csv,glob,re,collections as C
csv.field_size_limit(10**9)
G=C.defaultdict(C.Counter)
def rank(l,k):
    m=re.search(r'([^,]+?) \('+k+r'\)',l); return m[1].strip() if m else ''
def add(org,l):
    p='Virus' if 'Viruses (' in l else rank(l,'phylum') or '?'
    g=rank(l,'genus') or org.split()[0]; G[g][p]+=1; G[org.split()[0]][p]+=1
for f in glob.glob('mem/a*.tsv'):
    for r in csv.DictReader(open(f),delimiter='\t',quoting=csv.QUOTE_NONE): add(r['Organism'],r['Taxonomic lineage'])
def ph(o):
    if re.search(r'phage|virus',o,re.I): return 'Virus'
    w=[x for x in o.replace('[','').replace(']','').split() if x not in('Candidatus','uncultured','unclassified')]
    return G[w[0]].most_common(1)[0][0] if w and w[0] in G else '?'
sp=lambda o:' '.join(o.replace('[','').replace(']','').split()[:2])
K=json.load(open('keep.json'));out=[];c=C.Counter()
for k in K:
    m=json.load(open(f"full/{k['Cluster ID']}.json"))['results']
    S=C.defaultdict(set);gen=C.defaultdict(set);n=C.Counter()
    names={x.get('proteinName','') for x in m}
    for x in m:
        o=x.get('organismName','') or '?';p=ph(o);S[p].add(sp(o));gen[p].add(o.split()[0].strip('[]'));n[p]+=1
    k['n']=len(m);k['species']={p:sorted(s) for p,s in S.items()};k['genera']={p:len(s) for p,s in gen.items()}
    k['names']=sorted(names)
    informative=[x for x in names if x and not re.search(r'uncharacteri|hypothetical|unnamed|predicted protein|DUF\d|^deleted|unknown',x,re.I)]
    v=sorted((len(s) for p,s in S.items() if p not in('Virus','?')),reverse=True)
    if informative: c['a later member is named']+=1;continue
    if len(v)<2 : c['one phylum without the unknown']+=1;continue
    if v[1]<2: c['a single species on one side']+=1;continue
    c['two or more species on each side' if v[1]==2 else 'three or more species on each side']+=1; k['min']=v[1]; out.append(k)
print(c)
json.dump(out,open('sides.json','w'))
for k in sorted(out,key=lambda k:-k['min']):
    print(k['min'],k['Cluster ID'],'n',k['n'],'len',k['Length'],{p:len(s) for p,s in k['species'].items()},'|',' ; '.join(p[:8]+': '+', '.join(s[:3]) for p,s in k['species'].items())[:210],'| ref',round(k['ref'][0],2))
