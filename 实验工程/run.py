import argparse
import json
import platform
from pathlib import Path
from time import perf_counter
from datetime import datetime
import importlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/".deps"))

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('module',choices=['all','forecast','dispatch','control'])
parser.add_argument('--seed',type=int,default=11)
parser.add_argument('--profile',choices=['smoke','arrival-pilot','flexibility-pilot'],default='smoke')
args=parser.parse_args()
if args.profile!='smoke' and args.module!='dispatch':
    parser.error(f'{args.profile} requires the dispatch module')
out=root/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
out.mkdir(parents=True)
status={'seed':args.seed,'profile':args.profile,'python':platform.python_version(),'modules':{}}
modules=['forecast','dispatch','control'] if args.module=='all' else [args.module]
for name in modules:
    start=perf_counter()
    try:
        module=importlib.import_module('src.'+name)
        if args.profile=='flexibility-pilot':
            importlib.import_module('src.flexibility').run(root,out,args.seed)
        elif name=='dispatch':
            module.run(root,out,args.seed,profile=args.profile)
        else:
            module.run(root,out,args.seed)
        status['modules'][name]={'status':'ok','seconds':perf_counter()-start}
    except Exception as exc:
        status['modules'][name]={'status':'failed','error':repr(exc)}
        raise
    finally:
        (out/'run.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
print(out.relative_to(root).as_posix())
