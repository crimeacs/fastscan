import csv,collections as C,math,json
csv.field_size_limit(10**9)
W={'root','cellular organisms','Bacteria','Archaea','Eukaryota','Bacillati','Pseudomonadati','Opisthokonta','Metazoa','Fungi','Viridiplantae','Dikarya','Bilateria','Fungi incertae sedis','Fusobacteriati','Thermotogati','Methanobacteriati','Thermoproteati','Promethearchaeati','Viruses','PVC group','FCB group','environmental samples','unclassified Bacteria'}
R=[r for r in csv.DictReader(open('c5.tsv'),delimiter='\t',quoting=csv.QUOTE_NONE) if r['Common taxon'] in W]
def simple(s):
    n=len(s);c=C.Counter(s);b=-sum(v/n*math.log2(v/n) for v in c.values());w=len({s[i:i+3] for i in range(n-2)})
    return b<3.4 or w<.6*min(n-2,2000) or c['X']>.02*n
K=[r for r in R if not simple(r['Reference sequence'])]
print('broad',len(R),'after low complexity',len(K),C.Counter(r['Common taxon'] for r in K).most_common(12))
json.dump(K,open('broad.json','w'))
a=sorted({m.strip() for r in K for m in r['Cluster members'].split(';') if not m.strip().startswith('UPI')})
print('accessions',len(a),'clusters with only UniParc',sum(all(m.strip().startswith('UPI') for m in r['Cluster members'].split(';')) for r in K))
for i in range(0,len(a),200): open(f'mem/a{i//200:03d}.ids','w').write(','.join(a[i:i+200]))
