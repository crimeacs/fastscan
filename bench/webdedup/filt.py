"""filt.py IN.jsonl OUT.pass : one byte per line, 1 if the text passes FineWeb's four quality filters."""
import json, sys, warnings, logging
warnings.filterwarnings('ignore')
from datatrove.data import Document
from datatrove.pipeline.filters import GopherRepetitionFilter, GopherQualityFilter, C4QualityFilter, FineWebQualityFilter
fs=[GopherRepetitionFilter(),GopherQualityFilter(min_doc_words=50),C4QualityFilter(filter_no_terminal_punct=False),FineWebQualityFilter()]
out=bytearray()
for line in open(sys.argv[1]):
    doc=Document(text=json.loads(line)['text'],id='0',metadata={}); ok=1
    for f in fs:
        try: r=f.filter(doc)
        except Exception: r=False
        if r is not True: ok=0; break
    out.append(ok)
open(sys.argv[2],'wb').write(out)
