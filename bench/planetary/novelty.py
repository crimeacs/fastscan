"""What UniProt already says about 1,000 random shortlist proteins, and about the named proteins they match. Run with python3 -I."""
import json,glob,os,re,csv,random,math,collections as C
D=os.path.expanduser('~/.cache/fastscan-planetary/novelty/'); H=os.path.dirname(os.path.abspath(__file__))
load=lambda g:{e['primaryAccession']:e for f in sorted(glob.glob(D+g)) for e in json.load(open(f))['results']}
Q,K=load('ids?.json'),load('kn??.json')
R=list(csv.DictReader(open(H+'/new_matches_shortlist.tsv'),delimiter='\t',quoting=csv.QUOTE_NONE)); random.seed(20261224); R=random.sample(R,1000)
EXP={'EXP','IDA','IPI','IMP','IGI','IEP','HDA','HMP','HTP','HGI','HEP'}
SIG={'InterPro','Pfam','PANTHER','PROSITE','SMART','PRINTS','NCBIfam','PIRSF','HAMAP','SFLD','CDD','Gene3D','SUPFAM','FunFam'}
def look(e):
    x=C.defaultdict(list)
    for r in e.get('uniProtKBCrossReferences',[]): x[r['database']].append({p['key']:p['value'] for p in r.get('properties',[])}|{'id':r['id']})
    c={m['commentType'] for m in e.get('comments',[])}
    go=[(g['GoTerm'],g.get('GoEvidenceType','')) for g in x['GO']]
    fn=[t for t,_ in go if t[0] in 'FP' and t[2:] not in('protein binding','binding','ATP binding','metal ion binding','nucleotide binding','zinc ion binding')]
    exp=[t for t,v in go if t[0] in 'FP' and v.split(':')[0] in EXP and t[2:]!='protein binding']
    names=[p.get('EntryName','') for d in SIG for p in x[d]]
    real=[n for n in names if n and n!='-' and not re.search(r'DUF\d|UPF\d|unknown function|uncharacteri|^FAMILY NOT NAMED',n,re.I)]
    return dict(fn=fn,exp=exp,func=bool(c&{'FUNCTION','CATALYTIC ACTIVITY','PATHWAY'}),fam='SIMILARITY' in c,names=real,sig=[d for d in SIG if x[d]],c=c,
        year=e['entryAudit']['firstPublicDate'][:4],ip=bool(x['InterPro']))
def tier(l): return 'function' if l['fn'] or l['func'] else 'family' if l['fam'] or l['names'] else 'nothing'
def ci(k,n):
    p=k/n;z=1.96;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d;return f'{k} ({100*p:.1f}%, {100*(c-h):.0f}-{100*(c+h):.0f}%)'
T=C.defaultdict(list)
miss=0
for r in R:
    q,k=r['protein'].split('|')[1],r['known'].split('|')[1]
    if q not in Q or k not in K: miss+=1; continue
    T[tier(look(Q[q]))].append((r,look(Q[q]),look(K[k]),Q[q],K[k]))
print('missing',miss)
for t in ('function','family','nothing'):
    v=T[t];n=len(v); print('\n##',t,ci(n,1000))
    print(' known has function info',sum(tier(b)=='function' for _,a,b,_,_ in v),'| experimental function GO',sum(bool(b['exp']) for _,a,b,_,_ in v),'| function comment',sum('FUNCTION' in b['c'] for _,a,b,_,_ in v))
    print(' known has InterPro',sum(b['ip'] for _,a,b,_,_ in v),'| query has InterPro',sum(a['ip'] for _,a,b,_,_ in v),'| no signature at all',sum(not a['sig'] for _,a,b,_,_ in v))
    print(' first public',sorted(C.Counter(a['year'] for _,a,_,_,_ in v).items()))
    random.seed(3)
    for r,a,b,e,k in random.sample(v,min(12,n)): print('  ',r['protein'].split('|')[1],a['year'],r['organism'][:24],'->',r['known_name'][:48],'| has:',(a['fn'][:2] or a['names'][:2] or a['sig']),'| exp:',b['exp'][:2])
N=T['nothing']
lag=[x for x in N if x[2]['ip'] and not x[1]['sig']]
print('\nnothing, but the known protein has InterPro domains and the query no signatures (looks unprocessed):',len(lag))
rest=[x for x in N if x not in lag];print('nothing, other:',len(rest),'with experimental function in known',sum(bool(x[2]['exp']) for x in rest))
for r,a,b,e,k in rest[:40]: print('  ',r['protein'].split('|')[1],a['year'],r['length'],r['organism'][:24],'->',r['known_name'][:55],'| q sig',a['sig'],'| k sig',b['sig'],b['names'][:2],'| exp',b['exp'][:2])
# processing by year in all 1,000: how many have any signature, given that the known has InterPro
Y=C.defaultdict(lambda:[0,0])
for v in T.values():
    for _,a,b,_,_ in v:
        if b['ip']: Y[a['year']][0]+=1;Y[a['year']][1]+=bool(a['sig'])
print({y:f'{b}/{a}' for y,(a,b) in sorted(Y.items())})
print('last annotation update of unprocessed',C.Counter(x[3]['entryAudit']['lastAnnotationUpdateDate'][:7] for x in lag).most_common(6))
print('names of unprocessed',C.Counter(list(x[3]['proteinDescription'].get('submissionNames',[{}])[0].get('fullName',{}).get('value','?') for x in lag)).most_common(5), 'accession prefixes',C.Counter(x[3]['primaryAccession'][:5] for x in lag).most_common(8))
# Independent check: domains that UniProt found in the query against those of the protein it matched
print('\nfirst public, nothing',C.Counter(x[3]['entryAudit']['firstPublicDate'] for x in N).most_common(5),'| all others from 2026',C.Counter(x[3]['entryAudit']['firstPublicDate'] for t in('function','family') for x in T[t] if x[1]['year']=='2026').most_common(6))
ids=lambda e,db:{x['id'] for x in e.get('uniProtKBCrossReferences',[]) if x['database']==db}
for db in ('InterPro','Pfam','PANTHER'):
    P=[(ids(x[3],db),ids(x[4],db)) for t in('function','family') for x in T[t]]; P=[(a,b) for a,b in P if a and b]
    print(db,'both have',len(P),'share any',sum(bool(a&b) for a,b in P),'same set',sum(a==b for a,b in P))
    if db=='PANTHER': 
        P=[({i for i in a if ':' in i},{i for i in b if ':' in i}) for a,b in P];P=[(a,b) for a,b in P if a and b];print(' subfamily both',len(P),'same',sum(bool(a&b) for a,b in P))
# Family only: does UniProt list a family entry that already spells the name?
w=lambda s:{t for t in re.findall(r'[a-z0-9]+',s.lower()) if t not in('protein','probable','putative','subunit','of','and','the','like','family','containing','domain')}
F=[x for x in T['family'] if tier(x[2])=='function']
named=[x for x in F if any(len(w(n)&w(x[0]['known_name']))>=max(1,.6*len(w(x[0]['known_name']))) for n in x[1]['names'])]
print('family only, known has function',len(F),'name already in a family entry',len(named),'not',ci(len(F)-len(named),1000),'of those with experimental function',sum(bool(x[2]['exp']) for x in F if x not in named))
for x in [x for x in F if x not in named][:14]: print('  ',x[0]['known_name'][:50],'| has',x[1]['names'][:4],'| exp',x[2]['exp'][:1])
# The whole sweep: matches in the accession range of the newest entries
A=[l.split('\t',1)[0].split('|')[1] for l in open(os.path.expanduser('~/.cache/fastscan-planetary/sweep.tsv')) if l.startswith('tr|')]
new=[a for a in A if re.match('A0AC[ST]',a)]; print('all matches',len(A),'accessions A0ACS/A0ACT',len(new)); S9=[r['protein'].split('|')[1] for r in R]
s=[a for a in S9 if re.match('A0AC[ST]',a)];em={x[3]['primaryAccession'] for x in N};print('in sample, that range',len(s),'of them empty',sum(a in em for a in s))
