#!/usr/bin/env python3
"""Common Crawl WET files -> JSON Lines {url, text}, English pages of 50 words or more.
Usage: wet2jsonl.py OUT_DIR FILE.warc.wet.gz...   (one .jsonl per input, in parallel)"""
import gzip, json, os, sys
from multiprocessing import Pool

def convert(job):
    src, dst = job
    if os.path.exists(dst):
        return 0, 0
    seen = kept = 0
    with gzip.open(src, 'rb') as f, open(dst + '.part', 'w') as out:
        while True:
            line = f.readline()
            if not line:
                break
            if not line.startswith(b'WARC/1.0'):
                continue
            head = {}
            while True:
                line = f.readline().rstrip(b'\r\n')
                if not line:
                    break
                k, _, v = line.partition(b': ')
                head[k] = v
            body = f.read(int(head.get(b'Content-Length', 0)))
            if head.get(b'WARC-Type') != b'conversion':
                continue
            seen += 1
            if not head.get(b'WARC-Identified-Content-Language', b'').startswith(b'eng'):
                continue
            text = body.decode('utf-8', 'replace')
            if len(text.split()) < 50:
                continue
            kept += 1
            out.write(json.dumps({'url': head[b'WARC-Target-URI'].decode('utf-8', 'replace'), 'text': text}, ensure_ascii=False) + '\n')
    os.rename(dst + '.part', dst)
    return seen, kept

if __name__ == '__main__':
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    jobs = [(s, os.path.join(out, os.path.basename(s).replace('.warc.wet.gz', '.jsonl'))) for s in sys.argv[2:]]
    with Pool(10) as pool:
        totals = list(pool.imap_unordered(convert, jobs))
    print('pages', sum(t[0] for t in totals), 'kept', sum(t[1] for t in totals))
