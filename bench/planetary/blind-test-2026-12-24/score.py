"""Scores predictions.tsv against UniProt. Use: python3 -I score.py [PREDICTIONS.tsv]. Sends only public accessions."""
import collections, csv, math, os, random, sys, time, urllib.request
here = os.path.dirname(os.path.abspath(__file__))
P = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else here + '/predictions.tsv'), delimiter='\t', quoting=csv.QUOTE_NONE))
def get(ids):
    u = 'https://rest.uniprot.org/uniprotkb/accessions?format=tsv&size=500&fields=accession,protein_name,xref_interpro,xref_panther&accessions=' + ','.join(ids)
    for wait in (5, 15, 45, 0):
        try:
            time.sleep(.3)
            with urllib.request.urlopen(u, timeout=100) as r: return r.headers['X-UniProt-Release'], r.read().decode().splitlines()[1:]
        except OSError as e:
            if not wait: raise
            asked = str((getattr(e, 'headers', None) or {}).get('Retry-After', ''))
            time.sleep(max(wait, min(int(asked), 300) if asked.isdigit() else 0))
A = [p['accession'] for p in P]; now, releases = {}, set()
for i in range(0, len(A), 400):
    release, lines = get(A[i:i + 400]); releases.add(release)
    for l in lines: v = (l + '\t\t\t').split('\t'); now[v[0]] = v
S = lambda t: {x.strip() for x in t.split(';') if x.strip()}
sub = lambda t: {x for x in S(t) if ':SF' in x}
def share(k, n):
    if not n: return 'none to score'
    p, z = k / n, 1.96; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return f'{k} of {n} = {100 * p:.1f}% (95% interval {100 * (c - h):.1f}-{100 * (c + h):.1f})'
gone = [p for p in P if p['accession'] not in now]
# Main: entries that now have InterPro, and whose match had it when this was sealed.
M = [(p, S(p['known_interpro']), S(now[p['accession']][2])) for p in P if p['accession'] in now]
filled = [m for m in M if m[2]]; main = [m for m in filled if m[1]]
print('UniProt release', *releases, '| predictions', len(P), '| no longer listed', len(gone), '| filled in', len(filled), '| match had no InterPro', len(filled) - len(main))
print('MAIN  share an InterPro entry:', share(sum(bool(a & b) for _, a, b in main), len(main)))
for name, lo, hi in (('90-95%', 0, .95 - 1e-6), ('95-100%', .95 - 1e-6, 1), ('identical', 1, 2)):
    v = [m for m in main if lo <= float(m[0]['similarity']) < hi]; print('     ', name, share(sum(bool(a & b) for _, a, b in v), len(v)))
print('      same InterPro set:', share(sum(a == b for _, a, b in main), len(main)))
order = [m[1] for m in main]; random.Random(1).shuffle(order)
print('CHANCE predictions dealt out at random:', share(sum(bool(a & m[2]) for a, m in zip(order, main)), len(main)))
F = [(sub(p['known_panther']), sub(now[p['accession']][3])) for p, _, _ in M]; F = [(a, b) for a, b in F if a and b]
print('SECOND same PANTHER subfamily:', share(sum(bool(a & b) for a, b in F), len(F)))
print('names now given:', collections.Counter(now[p['accession']][1] for p, _, _ in M).most_common(5))
for p, a, b in [m for m in main if not m[1] & m[2]][:20]: print('  miss', p['accession'], p['predicted_name'], a, b)
