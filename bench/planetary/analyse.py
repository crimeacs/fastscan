"""Evidence, names and kingdoms behind the matches of `sweep stream`; writes the shortlist. Run with python3 -I."""
import csv,re,os,collections as C,random
H=os.path.expanduser; P=H('~/.cache/fastscan-planetary/')
B=H('~/.gemini/antigravity/brain/44b2e6f5-7798-4a1b-a8a8-78688742db40/scratch/')
pe={};ox={}
for l in open(B+'fullscale/uniprot/uniprot_sprot.fasta'):
    if l[0]=='>':
        i=l[1:].split(' ',1)[0];m=re.search(r' PE=(\d)',l);pe[i]=int(m[1]);ox[i]=re.search(r' OX=(\d+)',l)[1]
kd={}
for l in open(B+'trembl_rescue/speclist.txt',errors='replace'):
    m=re.match(r'^(\S{3,5})\s+([ABEVO])\s+(\d+):',l)
    if m: kd[m[3]]=m[2]
R=list(csv.DictReader(open(P+'sweep.tsv'),delimiter='\t',quoting=csv.QUOTE_NONE))
vague=re.compile(r'^(Protein [A-Za-z]|UPF|.*(uncharacteri[sz]ed|unknown function|DUF\d|hypothetical))|(^| )(homolog|-like protein)$',re.I)
nofn=re.compile(r'^Protein [A-Z0-9a-z._/-]+$|^Protein FAM|UPF\d|uncharacteri|unknown function|DUF\d|^(Transmembrane|Coiled-coil domain-containing|Zinc finger) protein \S+$|open reading frame|^Putative protein|ORF',re.I)
def norm(n): return re.sub(r'\W+',' ',re.sub(r'\(.*?\)|\[.*?\]','',n.lower())).strip()
def grp(r):
    s=float(r['similarity']); t='ident' if s>=1 else '95-100' if s>=.95-1e-6 else '90-95'
    return t,('old' if r['old_setting']=='1' else 'new')
G=C.defaultdict(list)
for r in R: G[grp(r)].append(r); G[('all',grp(r)[1])].append(r)
print('rows',len(R),'dup ids',len(R)-len({r['protein'] for r in R}))
for k,v in sorted(G.items()):
    n=len(v);f=lambda c:f'{100*sum(map(c,v))/n:.1f}%'
    print(k,n,'| PE1',f(lambda r:pe[r['known']]==1),'PE<=2',f(lambda r:pe[r['known']]<=2),'PE3',f(lambda r:pe[r['known']]==3),
     '| multi names',f(lambda r:int(r['names'])>1),'| no function in name',f(lambda r:bool(nofn.search(r['known_name']))),
     '| same genus',f(lambda r:r['organism'].split()[:1]==r['known_organism'].split()[:1]),'| len<100',f(lambda r:int(r['length'])<100))
    c=C.Counter((kd.get(r['taxon'],'?'),kd.get(ox[r['known']],'?')) for r in v); print('   kingdoms',c.most_common(9))
N=[r for r in R if r['old_setting']=='0']
print('useful new',sum(pe[r['known']]==1 and int(r['names'])==1 and not nofn.search(r['known_name']) for r in N), 'useful all',sum(pe[r['known']]==1 and int(r['names'])==1 and not nofn.search(r['known_name']) for r in R))
print('distinct known: all',len({r['known'] for r in R}),'new only',len({r['known'] for r in N}-{r['known'] for r in R if r['old_setting']=='1'}))
print('distinct organisms',len({r['taxon'] for r in R}))
print('top known new',C.Counter(r['known_name'] for r in N).most_common(25))
x=[r for r in R if kd.get(r['taxon'],'?')!='?' and kd.get(r['taxon'])!=kd.get(ox[r['known']])]
print('cross known-kingdom',len(x),C.Counter(grp(r) for r in x))
random.seed(1)
for r in random.sample(N,15): print(r['length'],r['similarity'],r['names'],pe[r['known']],r['organism'][:40],'->',r['known_name'][:60],'/',r['known_organism'][:35])
print('cross');
for r in random.sample([r for r in x if r['old_setting']=='0'],min(12,len([r for r in x if r['old_setting']=='0']))): print(r['length'],r['similarity'],r['organism'][:40],'->',r['known_name'][:60],'/',r['known_organism'][:35])
# name agreement among curated proteins, best other named match per query, by band
S=[l.rstrip('\n').split('\t')[:3] for l in open(H('~/.cache/fastscan-joinkey/d/sprot.tsv'))]
T=C.defaultdict(list)
for l in open(P+'truth.tsv'):
    q,i,s=l.split()[:3];T[int(q)].append((float(s),int(i)))
A=C.defaultdict(lambda:[0,0,0])
for q,v in T.items():
    v=[(s,i) for s,i in v if i!=q]
    if not v: continue
    s,i=max(v,key=lambda t:(t[0],-t[1])); b='ident' if s>=1 else '95-100' if s>=.95-1e-6 else '90-95'
    A[b][0]+=1;A[b][1]+=S[q][1]==S[i][1];A[b][2]+=norm(S[q][1])==norm(S[i][1])
print({k:(v[0],round(v[1]/v[0],3),round(v[2]/v[0],3)) for k,v in A.items()})
random.seed(2);d=[]
for q,v in T.items():
    v=[(s,i) for s,i in v if i!=q]
    if v:
        s,i=max(v,key=lambda t:(t[0],-t[1]))
        if s<.95 and norm(S[q][1])!=norm(S[i][1]): d.append((round(s,3),S[q][1][:70],S[i][1][:70]))
for t in random.sample(d,min(20,len(d))): print(t)
# Why the old setting did better than in stage 0: proteins with one possible match against those with several
Q=[r for r in R if float(r['similarity'])<.95-1e-6]
for t,f in (('one match',lambda m:m==1),('2-4',lambda m:2<=m<=4),('5+',lambda m:m>4)):
    v=[r for r in Q if f(int(r['matches']))]; print('90-95',t,len(v),'old finds %.3f'%(sum(r['old_setting']=='1' for r in v)/len(v)))
e=[r for r in N if kd.get(ox[r['known']])=='E'];print('new, known protein is eukaryotic',len(e),len(e)/len(N))
print('new human',sum(r['taxon']=='9606' for r in N),'all human',sum(r['taxon']=='9606' for r in R)); print('top organisms new',C.Counter(r['organism'][:45] for r in N).most_common(12))
short=[r for r in N if pe[r['known']]==1 and int(r['names'])==1 and not nofn.search(r['known_name'])]
short.sort(key=lambda r:(-float(r['similarity']),r['protein']))
O=os.path.dirname(os.path.abspath(__file__))+'/new_matches_shortlist.tsv'
with open(O,'w') as o:
    k=['protein','organism','length','known','known_name','known_organism','similarity','matches']
    print(*k,sep='\t',file=o)
    for r in short: print(*(r[c] for c in k),sep='\t',file=o)
print('shortlist',len(short),'cross-kingdom inside',sum(r in x for r in short))
