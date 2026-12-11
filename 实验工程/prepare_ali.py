"""Rebuild the bounded Alibaba task fixture from the official task archive."""
import csv
import io
from pathlib import Path
import tarfile

raw = Path(__file__).resolve().parent / 'data/raw'
target = raw / 'ali_subset.csv'
temporary = target.with_suffix('.build')
count = 0
with tarfile.open(raw/'pai_task_table.tar.gz') as archive:
    member = archive.getmember('pai_task_table.csv')
    with io.TextIOWrapper(archive.extractfile(member)) as source, temporary.open('w', newline='') as dest:
        writer = csv.writer(dest)
        writer.writerow(['submit_time', 'duration', 'num_gpu'])
        for row in csv.reader(source):
            try:
                start, end, gpu = map(float, (row[4], row[5], row[8]))
            except (ValueError, IndexError):
                continue
            if 0 < gpu <= 200 and 20 <= end-start <= 900 and row[3] == 'Terminated':
                writer.writerow([start, end-start, gpu/100])
                count += 1
                if count == 5000:
                    break
temporary.replace(target)
print(f'{count} tasks; submit_time is a smoke fixture alias for task start_time')
