"""Download and identify the original inputs used by the G1 protocol."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import io
import json
from http.client import HTTPException
from pathlib import Path
import shutil
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
import zipfile

from prepare_ali_join import sha256

MIT = "https://mit-supercloud-dataset.s3.amazonaws.com/"
ALI = "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/"
BURST_REV = "8345c824bf744e21692186af2835521ba75e5f6d"
BURST_HASH = "46fc9480ef0b748ecb2b51d512ff08c196b031782cbe6f78e28044d768e86d5a"
BURST_ARCHIVE = f"https://codeload.github.com/HPMLL/BurstGPT/zip/{BURST_REV}"
BURST_RAW = f"https://raw.githubusercontent.com/HPMLL/BurstGPT/{BURST_REV}/data/BurstGPT_1.csv"
GENTD = "https://api.github.com/repos/alibaba/clusterdata/git/blobs/db8d3cfaea62e7086aff40e98ab6446619d9e5ce"
PRICE_ID = "4f27eea5-7038-4f73-9740-e3e4ad47c26a"
START = datetime(2024, 1, 1, tzinfo=timezone.utc)
STATIONS = {"london": (13, 51.5074, -0.1278), "manchester": (3, 53.4808, -2.2426),
            "edinburgh": (2, 55.9533, -3.1883)}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_bytes((json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n").encode("utf-8"))
    pending.replace(path)


def fetch(url, path, *, digest=None, size=None, transform=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (size is None or path.stat().st_size == size):
        if digest is None or sha256(path) == digest:
            return
    part = path.with_suffix(path.suffix + ".part")
    error = None
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "thesis-g1-repro"})
            with urlopen(request, timeout=30) as reply, part.open("wb") as out:
                if transform is None:
                    shutil.copyfileobj(reply, out)
                else:
                    out.write(transform(reply.read()))
            if (size is not None and part.stat().st_size != size) or (
                digest is not None and sha256(part) != digest
            ):
                raise ValueError(f"invalid size or SHA-256 for {path.name}")
            part.replace(path)
            return
        except (OSError, ValueError, HTTPException, zipfile.BadZipFile) as exc:
            error = exc
            if attempt < 2:
                time.sleep(attempt + 1)
    raise RuntimeError(f"{url}: {error}") from error


def burst_csv(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as source:
        return source.read(f"BurstGPT-{BURST_REV}/data/BurstGPT_1.csv")


def mit_options(prefix):
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    options = {"list-type": "2", "prefix": "datacenter-challenge/202201/gpu/" + prefix}
    while True:
        with urlopen(MIT + "?" + urlencode(options), timeout=20) as stream:
            root = ET.parse(stream)
        for node in root.findall("s:Contents", ns):
            key = node.findtext("s:Key", namespaces=ns)
            size = int(node.findtext("s:Size", namespaces=ns))
            if key.endswith(".csv") and 500_000 <= size <= 2_000_000:
                yield {"file": Path(key).name, "url": MIT + key, "expected_bytes": size}
        token = root.findtext("s:NextContinuationToken", namespaces=ns)
        if not token:
            break
        options["continuation-token"] = token


def utc_minute(value):
    return value.strftime("%Y-%m-%dT%H:%MZ")


def exogenous_urls():
    sql = (f'SELECT "Date", "Delivery Period", "Price" FROM "{PRICE_ID}" '
           '''WHERE "Date">='2024-01-01' AND "Date"<'2024-01-29' ORDER BY "Date", "Delivery Period"''')
    yield "price.json", "https://api.neso.energy/api/3/action/datastore_search_sql?" + urlencode({"sql": sql})
    weather = {"latitude": ",".join(str(s[1]) for s in STATIONS.values()),
               "longitude": ",".join(str(s[2]) for s in STATIONS.values()),
               "start_date": "2024-01-01", "end_date": "2024-01-28",
               "hourly": "temperature_2m,relative_humidity_2m", "timezone": "UTC"}
    yield "weather.json", "https://archive-api.open-meteo.com/v1/archive?" + urlencode(weather)
    for station, (region, _, _) in STATIONS.items():
        for week in range(4):
            start = utc_minute(START + timedelta(weeks=week))
            end = utc_minute(START + timedelta(weeks=week + 1))
            yield f"carbon-{station}-{week + 1}.json", (
                f"https://api.carbonintensity.org.uk/regional/intensity/{start}/{end}/regionid/{region}"
            )


def fetch_external(raw, lock):
    def retrieve(item):
        name, url = item
        fetch(url, raw / name, digest=lock.get(name, {}).get("sha256"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(retrieve, exogenous_urls()))
