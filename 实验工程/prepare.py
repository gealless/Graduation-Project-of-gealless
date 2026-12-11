from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, shutil, tarfile, urllib.request

root = Path(__file__).resolve().parent
raw = root / 'data/raw'
upstream = root / 'upstream'
for folder in (raw, upstream, root/'runs', root/'reports'):
    folder.mkdir(parents=True, exist_ok=True)
repos = {
    'Time-Series-Library': ('thuml/Time-Series-Library', '4e938a1767106324dd753b2a44832bf870a0252e'),
    'SustainDC': ('HewlettPackard/dc-rl', 'a92b4755aca560e34a98d14028dda629eb968482'),
    'SustainCluster': ('HewlettPackard/sustain-cluster', '3f6ea95cb835b89ba50b0ef76d66d14b8037643e'),
}
sources = [(name, f'https://codeload.github.com/{repo}/tar.gz/{rev}', upstream/f'{name}.tar.gz', rev) for name,(repo,rev) in repos.items()]
sources.append(('M100-tools','https://gitlab.com/api/v4/projects/ecs-lab%2Fexadata/repository/archive.tar.gz?sha=db994a39cb256da3d623fbfe28257a4531db075f',upstream/'M100-tools.tar.gz','db994a39cb256da3d623fbfe28257a4531db075f'))
for table in ('task','job','group_tag'):
    name=f'pai_{table}_table.tar.gz'
    sources.append((name,f'https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/{name}',raw/name,None))
def acquire(item):
    name,url,path,revision=item
    record=dict(name=name,url=url,revision=revision)
    try:
        if not path.exists():
            part=path.with_suffix(path.suffix+'.part')
            start=part.stat().st_size if part.exists() else 0
            headers={'User-Agent':'Academic research'}
            if start:
                headers['Range']=f'bytes={start}-'
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=30) as response:
                append=start and response.status==206 and response.headers.get('Content-Range','').startswith(f'bytes {start}-')
                with part.open('ab' if append else 'wb') as stream:
                    shutil.copyfileobj(response,stream,1024*1024)
            part.replace(path)
        record.update(bytes=path.stat().st_size, sha256=digest(path))
        if revision:
            target=upstream/name
            if not target.exists():
                staging=upstream/(name+'.extracting')
                staging.mkdir(exist_ok=True)
                with tarfile.open(path) as archive:
                    for member in archive:
                        segments=Path(member.name).parts[1:]
                        if not segments or not member.isfile():
                            continue
                        dest=staging.joinpath(*segments)
                        if staging.resolve() not in dest.resolve().parents:
                            raise ValueError(member.name)
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        with archive.extractfile(member) as src,dest.open('wb') as dst:
                            shutil.copyfileobj(src,dst)
                staging.rename(target)
            record['license_file']=next((p.name for p in target.glob('LICENSE*')),None)
    except Exception as exc:
        record['error']=str(exc)
    print(name,record.get('error',record.get('bytes')),flush=True)
    return record

def digest(path):
    sha=hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(1024*1024),b''):
            sha.update(block)
    return sha.hexdigest()

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=list(pool.map(acquire,sources))
    evidence=root.parent/'研究背景调研和选题/证据/数据核验'
    for label,name in [('gentd','GenTD26_公开请求表.csv'),('mit_smoke','MIT_GPU_原始样本.csv')]:
        target=raw/f'{label}.csv'
        shutil.copy2(evidence/name,target)
        records.append(dict(name=label,source=str(evidence/name),bytes=target.stat().st_size,sha256=digest(target)))
    for i,(key,query) in enumerate([
        ('M100_rack','https://zenodo.org/api/records/7541722'),
        ('M100_facility','https://zenodo.org/api/records/7588815')]):
        try:
            with urllib.request.urlopen(query,timeout=10) as response:
                entries=json.load(response)
            records.append(dict(name=key,url=query,files=[(f['key'],f['size']) for f in entries.get('files',[])]))
        except Exception as exc:
            records.append(dict(name=key,url=query,error=str(exc)))
    (root/'reports/sources.json').write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf-8')
