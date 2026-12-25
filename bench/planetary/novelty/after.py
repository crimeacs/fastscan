"""Checks added AFTER the first result: do the NOTHING proteins sit in a UniRef90 cluster with a telling name, and are they simply new entries?"""
import collections, json, re, urllib.parse, math
src = open("lookup.py").read().split("rows = random")[0]; exec(src)
D = json.load(open("lookup.json")); same = lambda o: bool({c[0] for c in o["u90"]} & {c[0] for c in o["k90"]}); no = [o for o in D if not same(o) and not o["sig"] and not o["go"]]
vague = re.compile(r"uncharacteri[sz]ed|hypothetical|unnamed|domain-containing|predicted protein|whole genome|^cluster: (protein|expressed protein|isoform \w+)$|DUF\d|chromosome|genomic scaffold", re.I)
info = {}
for i in range(0, 300, 100):
    for e in get(f"{B}/uniprotkb/accessions?" + urllib.parse.urlencode(dict(accessions=",".join(o["a"] for o in D[i:i + 100]), fields="accession,protein_name,date_created,date_modified,version", format="json", size=100)))["results"]: info[e["primaryAccession"]] = e
def nm(e):
    d = e["proteinDescription"]; n = d.get("recommendedName") or (d.get("submissionNames") or [{}])[0]; return n.get("fullName", {}).get("value", "")
def wil(k, n):
    p = k / n; z = 1.96; c = p + z * z / 2 / n; h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n); return f"{(c-h)/(1+z*z/n):.0%}-{(c+h)/(1+z*z/n):.0%}"
print("NOTHING", len(no), wil(len(no), 300), "| same cluster", wil(sum(map(same, D)), 300))
print("current names", collections.Counter(nm(info[o["a"]]) for o in D).most_common(5))
for lab, S in (("all", D), ("NOTHING", no), ("rest", [o for o in D if o not in no])): print(lab, "created", sorted(collections.Counter(info[o["a"]]["entryAudit"]["firstPublicDate"][:7] for o in S).items())[-8:], "since 2026:", sum(info[o["a"]]["entryAudit"]["firstPublicDate"] >= "2026" for o in S), "of", len(S))
print("organisms, NOTHING", collections.Counter(o["organism"] for o in no).most_common(6))
v = [o for o in no if all(vague.search(c[1]) for c in o["u90"])]; print("NOTHING with a vague cluster name:", len(v), wil(len(v), 300))
for o in v: print(" ", o["a"], o["organism"][:28], o["length"], o["known_name"][:50], o["similarity"], "|", o["u90"][0][1][9:60], o["u90"][0][2])
json.dump(dict(nothing=[o["a"] for o in no], vague=[o["a"] for o in v]), open("after.json", "w"))
