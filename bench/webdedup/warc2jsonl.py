#!/usr/bin/env python3
"""warc2jsonl.py OUT_DIR WORKERS < list of Common Crawl WARC paths
Fetches each file, takes the main text of its pages with trafilatura as FineWeb does (favour precision, no
comments, repeated parts removed), keeps English texts of 50 words or more, and deletes the download."""
import json, os, sys, subprocess
from multiprocessing import Pool

def convert(job):
    path, out = job
    dst = os.path.join(out, os.path.basename(path).replace('.warc.gz', '.jsonl'))
    if os.path.exists(dst):
        return 0, 0
    from warcio.archiveiterator import ArchiveIterator
    from trafilatura import extract
    import py3langid
    raw = dst + '.warc.gz'
    subprocess.run(['curl', '-s', '--retry', '4', '-o', raw, 'https://data.commoncrawl.org/' + path], check=True)
    seen = kept = 0
    with open(raw, 'rb') as f, open(dst + '.part', 'w') as o:
        for record in ArchiveIterator(f):
            if record.rec_type != 'response' or 'html' not in (record.http_headers.get_header('Content-Type') or ''):
                continue
            seen += 1
            try:
                text = extract(record.content_stream().read(), favor_precision=True, include_comments=False, deduplicate=True)
            except Exception:
                text = None
            if not text or len(text.split()) < 50 or py3langid.classify(text[:2000])[0] != 'en':
                continue
            kept += 1
            o.write(json.dumps({'url': record.rec_headers.get_header('WARC-Target-URI'), 'text': text}, ensure_ascii=False) + '\n')
    os.remove(raw)
    os.rename(dst + '.part', dst)
    return seen, kept

if __name__ == '__main__':
    out, workers = sys.argv[1], int(sys.argv[2])
    os.makedirs(out, exist_ok=True)
    with Pool(workers) as pool:
        totals = list(pool.imap_unordered(convert, [(line.strip(), out) for line in sys.stdin if line.strip()]))
    print('pages', sum(t[0] for t in totals), 'kept', sum(t[1] for t in totals))
