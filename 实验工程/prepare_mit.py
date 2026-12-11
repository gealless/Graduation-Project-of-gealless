"""Acquire bounded real GPU traces by distinct job ID."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parent
out = root / 'data/raw/mit_jobs'
out.mkdir(parents=True, exist_ok=True)
base = 'https://mit-supercloud-dataset.s3.amazonaws.com/'
prefix = 'datacenter-challenge/202201/gpu/0000/'
ns = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}
with urllib.request.urlopen(base+'?list-type=2&max-keys=200&prefix='+prefix, timeout=20) as response:
    listing = ET.parse(response)
jobs = {}
for entry in listing.findall('s:Contents', ns):
    key = entry.findtext('s:Key', namespaces=ns)
    size = int(entry.findtext('s:Size', namespaces=ns))
    name = key.rsplit('/', 1)[-1]
    if name.endswith('.csv') and 500_000 <= size <= 2_000_000:
        jobs.setdefault(name.split('-')[0], (key,size))
def acquire(item):
    key,size=item
    record={'url':base+key,'expected_bytes':size}
    target=out/key.rsplit('/',1)[-1]
    try:
        if not target.exists() or target.stat().st_size!=size:
            with urllib.request.urlopen(base+key,timeout=20) as response:
                content=response.read(size+1)
            if len(content)!=size:
                raise ValueError('incomplete trace')
            temp=target.with_suffix('.part')
            temp.write_bytes(content)
            temp.replace(target)
        record.update(file=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    except Exception as exc:
        record['error']=str(exc)
    return record
with ThreadPoolExecutor(max_workers=4) as pool:
    records=list(pool.map(acquire,list(jobs.values())[:24]))
(root/'reports/mit_jobs.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print(sum('file' in row for row in records), 'distinct job files')
