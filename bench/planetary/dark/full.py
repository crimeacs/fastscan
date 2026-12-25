import json,os,time,urllib.request,urllib.error
K=[k['Cluster ID'] for k in json.load(open('keep.json'))]; K=[k for k in K if not(os.path.exists(f'full/{k}.json') and os.path.getsize(f'full/{k}.json'))]
print('to fetch',len(K),flush=True); bad=0
for k in K:
    for t in range(6):
        try:
            d=urllib.request.urlopen(f'https://rest.uniprot.org/uniref/{k}/members?size=500',timeout=60).read(); open(f'full/{k}.json','wb').write(d); time.sleep(1); break
        except urllib.error.HTTPError as e:
            if e.code!=429: print(k,e.code); bad+=1; break
            a=e.headers.get('Retry-After'); 
            if t==0: print('wait',a,flush=True)
            time.sleep(int(a) if a and a.isdigit() else 20*(t+1))
print('done; failed',bad)
