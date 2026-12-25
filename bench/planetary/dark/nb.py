"""For members of the surviving clusters: where the gene lies, how long the contig is, and what its neighbours are called."""
import json,re,time,urllib.request,urllib.parse,collections as C,sys
def get(u,wait=.4):
    for t in range(5):
        try:
            time.sleep(wait); return urllib.request.urlopen(u,timeout=60).read().decode(errors='replace')
        except Exception as e:
            time.sleep(5*(t+1)); err=e
    return ''
S=json.load(open('sides.json')); exec(open('sides.py').read().split('K=json.load')[0])  # the phylum lookup of sides.py
pick={}
for k in S:
    m=json.load(open(f"full/{k['Cluster ID']}.json"))['results']; got=C.defaultdict(dict)
    for x in m:
        if not x['memberIdType'].startswith('UniProtKB'): continue
        o=x.get('organismName','?'); p=ph(o)
        if p in('Virus','?'): continue
        if sp(o) not in got[p] and len(got[p])<2: got[p][sp(o)]=x['accessions'][0]
    pick[k['Cluster ID']]={p:list(v.items()) for p,v in got.items()}
acc=sorted({a for v in pick.values() for l in v.values() for _,a in l}); print('members',len(acc),flush=True)
U={}
for i in range(0,len(acc),100):
    t=get('https://rest.uniprot.org/uniprotkb/accessions?format=tsv&size=500&fields=accession,xref_embl_full,encoded_in,gene_names&accessions='+','.join(acc[i:i+100]),1.5)
    for l in t.splitlines()[1:]: v=(l+'\t\t\t').split('\t'); U[v[0]]=v
E='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
R={}
for n,a in enumerate(acc):
    v=U.get(a); r={'encoded':v[2] if v else '','gene':v[3] if v else ''}; R[a]=r
    pid=re.search(r'\b([A-Z]{3}\d{5,7}\.\d+)',v[1]) if v else None
    if not pid: r['why']='no protein id'; continue
    g=get(E+f'efetch.fcgi?db=protein&id={pid[1]}&rettype=gp&retmode=text')
    m=re.search(r'/coded_by="(?:complement\()?(?:join\()?([A-Z0-9_]+\.\d+):<?(\d+)\.\.>?(\d+)',g.replace('\n                     ',''))
    if not m: r['why']='no location'; continue
    c,a0,b0=m[1],int(m[2]),int(m[3]); lo=max(1,a0-7000)
    f=get(E+f'efetch.fcgi?db=nuccore&id={c}&seq_start={lo}&seq_stop={b0+7000}&rettype=gb&retmode=text')
    ln=re.search(r'REGION: |LOCUS\s+\S+\s+(\d+) bp',f); r['contig']=c
    s=get(E+f'esummary.fcgi?db=nuccore&id={c}&retmode=json'); 
    try: d=next(v for k,v in json.loads(s)['result'].items() if k!='uids'); r['len']=d.get('slen'); r['title']=d.get('title','')[:90]; r['plasmid']=('plasmid' in d.get('title','').lower()) or bool(d.get('plasmid'))
    except Exception: pass
    cds=[]
    for b in re.split(r'\n     (?=CDS )',f)[1:]:
        loc=re.search(r'(\d+)\.\.>?(\d+)',b); pr=re.search(r'/product="([^"]+)"',b.replace('\n                     ',' ')); pi=re.search(r'/protein_id="([^"]+)"',b)
        if loc: cds.append((int(loc[1]),pr[1] if pr else ('pseudo' if '/pseudo' in b else '?'),pi[1] if pi else ''))
    me=a0-lo+1; cds.sort(); i=min(range(len(cds)),key=lambda i:abs(cds[i][0]-me)) if cds else 0
    r['near']=[x[1] for x in cds[max(0,i-5):i+6]]; r['at']=i-max(0,i-5); r['start']=a0
    if n%20==0: print(n,flush=True)
json.dump({'pick':pick,'R':R},open('nb.json','w')); print('done')
