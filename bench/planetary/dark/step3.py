import csv,json,glob,re,collections as C
csv.field_size_limit(10**9)
M={}
for f in glob.glob('mem/a*.tsv'):
    for r in csv.DictReader(open(f),delimiter='\t',quoting=csv.QUOTE_NONE): M[r['Entry']]=r
K=json.load(open('broad.json')); h=list(next(iter(M.values())));print(h)
S=[c for c in h if c in('InterPro','Pfam','PANTHER','NCBIfam','CDD','Gene3D','SUPFAM','FunFam','PROSITE','HAMAP','Gene Ontology IDs')];print(S)
bad=re.compile(r'uncharacteri[sz]ed|hypothetical|^\s*$|unnamed|predicted protein|unknown function|DUF\d|^deleted|^ORF',re.I)
def rank(r,k):
    m=re.search(r'([^,]+?) \('+k+r'\)',r['Taxonomic lineage']); return m[1].strip() if m else ''
def dom(r):
    l=r['Taxonomic lineage']; return next((d for d in('Viruses','Eukaryota','Bacteria','Archaea') if l.startswith(d) or f', {d} (' in l or f'{d} (' in l),'?')
def phy(r):
    d=dom(r); return 'Virus' if d=='Viruses' else rank(r,'phylum') or d+'?'
c=C.Counter();out=[]
for k in K:
    m=[M[a.strip()] for a in k['Cluster members'].split(';') if a.strip() in M]
    t=k['Common taxon'];c['all']+=1
    if not m: c['no UniProt record']+=1;continue
    if any(any(r[s].strip() for s in S) for r in m): c['a member has a signature']+=1;continue
    if any(not bad.search(r['Protein names']) for r in m): c['a member is named']+=1;continue
    if all(r['Date of creation']=='2026-11-04' for r in m): c['all new, unprocessed']+=1;continue
    P=C.Counter(phy(r) for r in m); D=C.Counter(dom(r) for r in m)
    if len(P)<2: c['one phylum among the listed members']+=1;continue
    c['left']+=1; k['phyla']=dict(P);k['dom']=dict(D);k['m']=[(r['Entry'],r['Organism'],phy(r),r['EMBL'][:40],r['Date of creation']) for r in m];out.append(k)
print(c.most_common());json.dump(out,open('left.json','w'))
print(C.Counter(tuple(sorted(k['dom'])) for k in out).most_common())
print(C.Counter(tuple(sorted(k['phyla'])) for k in out).most_common(25))
for k in sorted(out,key=lambda k:-sorted(k['phyla'].values())[-2])[:40]: print(k['Cluster ID'],k['Size'],'len',k['Length'],k['phyla'],'|',[x[1][:26] for x in k['m']][:5])
