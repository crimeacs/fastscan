import csv, json, random, subprocess, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
B = "https://rest.uniprot.org"
def get(u):
    for k in range(5):
        r = subprocess.run(["curl", "-sf", "-m", "60", u], capture_output=True, text=True)
        if r.returncode == 0: return json.loads(r.stdout)
        time.sleep(2 ** k)
    raise SystemExit(("failed", r.returncode, u[:200]))
rows = random.Random(7).sample(list(csv.DictReader(open("../new_matches_shortlist.tsv"), delimiter="\t")), 300)
for r in rows: r["a"], r["k"] = r["protein"].split("|")[1], r["known"].split("|")[1]
SIG = "interpro pfam panther cdd smart prosite supfam gene3d ncbifam hamap pirsf prints sfld".split(); F = "accession,protein_name,go_id,keyword,cc_similarity,cc_function,annotation_score,date_modified," + ",".join("xref_" + s for s in SIG)
ent = {}
for i in range(0, 300, 100):
    for e in get(f"{B}/uniprotkb/accessions?" + urllib.parse.urlencode(dict(accessions=",".join(r["a"] for r in rows[i:i + 100]), fields=F, format="json", size=100)))["results"]: ent[e["primaryAccession"]] = e
def mapped(ids):
    r = subprocess.run(["curl", "-sf", "-m", "60", "--form-string", "from=UniProtKB_AC-ID", "--form-string", "to=UniRef90", "--form-string", "ids=" + ",".join(ids), f"{B}/idmapping/run"], capture_output=True, text=True); assert r.returncode == 0, r.returncode
    job = json.loads(r.stdout)["jobId"]
    for _ in range(40):
        j = get(f"{B}/idmapping/status/{job}")
        if j.get("jobStatus") not in ("NEW", "RUNNING"): break
        time.sleep(3)
    else: raise SystemExit("mapping job did not finish")
    cl = {i: [] for i in ids}
    for c in get(f"{B}/idmapping/uniref/results/stream/{job}?format=json")["results"]: cl[c["from"]].append((c["to"]["id"], c["to"].get("name", ""), c["to"].get("memberCount")))
    return cl
cl = mapped(sorted({r["a"] for r in rows} | {r["k"] for r in rows}))
out = []
for r in rows:
    e = ent.get(r["a"], {}); x = e.get("uniProtKBCrossReferences", []); db = {c["database"] for c in x}
    out.append({**r, "entry": bool(e) and e.get("entryType") != "Inactive", "sig": sorted(db - {"GO"}), "go": sum(c["database"] == "GO" for c in x), "name": e.get("proteinDescription", {}), "comments": [c["commentType"] for c in e.get("comments", [])], "u90": cl[r["a"]], "k90": cl[r["k"]]})
json.dump(out, open("lookup.json", "w")); n = len(out); act = [o for o in out if o["entry"]]; same = lambda o: bool({c[0] for c in o["u90"]} & {c[0] for c in o["k90"]})
print("entries found and active", len(act), "of", n, "| no UniRef90 found: unnamed", sum(not o["u90"] for o in out), "known", sum(not o["k90"] for o in out))
print("same UniRef90 cluster", sum(map(same, out)), "| signature", sum(bool(o["sig"]) for o in act), "| GO", sum(o["go"] > 0 for o in act))
no = [o for o in act if not same(o) and not o["sig"] and not o["go"]]; print("NOTHING", len(no), f"{len(no)/len(act):.0%}"); print("not same cluster but signature", sum(bool(o["sig"]) and not same(o) for o in act))
import collections; print(collections.Counter(s for o in act for s in o["sig"]).most_common(8))
for o in no[:25]: print(o["a"], o["organism"][:32], "|", o["length"], "|", o["k"], o["known_name"][:60], "|", o["known_organism"][:28], o["similarity"], "| cluster", o["u90"][0][1][:50] if o["u90"] else "-", o["u90"][0][2] if o["u90"] else "")
