import json,glob,collections as C,random
B='TCAG';A='FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG'
T={a+b+c:A[16*i+4*j+k] for i,a in enumerate(B) for j,b in enumerate(B) for k,c in enumerate(B)}
F=[]
for f in glob.glob('rrna/*.fa'):
    t=open(f).read().split('\n',1); s=t[1].replace('\n','').upper().replace('U','T'); n=t[0][1:70]
    for d,q in(('+',s),('-',s[::-1].translate(str.maketrans('ACGT','TGCA')))):
        for o in range(3): F.append((n+d,''.join(T.get(q[i:i+3],'X') for i in range(o,len(q)-2,3))))
ix=C.defaultdict(list)
for k,(n,s) in enumerate(F):
    for i in range(len(s)-3):
        if '*' not in s[i:i+4]: ix[s[i:i+4]].append((k,i))
def hit(p,W=40):
    best=(0,'');seen=set()
    for i in range(len(p)-3):
        for k,j in ix.get(p[i:i+4],()):
            d=(k,j-i,i//20)
            if d in seen: continue
            seen.add(d); s=F[k][1]
            for a in range(max(0,i-W+4,i-j),i+1,4):
                b=a+j-i; x=p[a:a+W];y=s[b:b+W]
                if len(x)==W==len(y): m=sum(u==v for u,v in zip(x,y))/W; best=max(best,(m,F[k][0]))
    return best
L=json.load(open('left.json')); w=set(open('want.txt').read().split())
sh=[];random.seed(1);c=C.Counter();keep=[]
for k in L:
    if k['Cluster ID'] not in w: continue
    s=k['Reference sequence'];h=hit(s);r=''.join(random.sample(s,len(s)));sh.append(hit(r)[0])
    k['ref']=h
    if h[0]>=.5: c[h[1][:52]]+=1
    else: keep.append(k)
print('shuffled control, highest',max(sh));print('ribosomal or vector',sum(c.values()),c.most_common(12));print('keep',len(keep))
json.dump(keep,open('keep.json','w'))
