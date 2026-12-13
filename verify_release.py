"""Verify the versioned files, then run the two standard-library checks."""
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import csv
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def integrity():
    seen = set()
    for line in (ROOT/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        parts = PurePosixPath(name)
        if not name or parts.is_absolute() or '..' in parts.parts or '\\' in name or ':' in name or name in seen:
            raise ValueError('Invalid manifest entry')
        seen.add(name)
        file = ROOT / name
        if not file.is_file():
            raise FileNotFoundError(f'Missing {name}. Verify the complete repository, not an update overlay.')
        payload = file.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError('SHA-256 mismatch: '+name+' (check for Git line-ending conversions)')
        if file.suffix == '.zip':
            with ZipFile(file) as z:
                if z.testzip() is not None:
                    raise ValueError('Failed ZIP check: '+name)
    required = {'CITATION.cff','LICENSE','benchmark/run.py','temporal/run.py',
                'VWCS_Reproducibility_Package_1.0.4.8.zip','VWCS_Shared_Noise_Control.zip'}
    if not required.issubset(seen):
        raise ValueError('Missing required manifest entries')
    print(f'PASS: {len(seen)} SHA-256 digests and both historical archives.', flush=True)


def crosswalk():
    def table(name):
        with (ROOT/name).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    archive = table('temporal/expected/metrics.csv')
    replay = table('replay/reference.csv')
    if len(archive) != 155 or len(replay) != len(archive):
        raise ValueError('Unexpected temporal grid size')
    for a,b in zip(archive,replay):
        if a['scenario'] in ('A','B','C','D','E'):
            a['scenario'] = 'P'+str('ABCDE'.index(a['scenario'])+1)
        if a != b:
            raise ValueError('Temporal and replay records differ: '+str(a))
    print('PASS: temporal record IDs and P1-P5 correspond to all 155 replay rows.', flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    integrity()
    crosswalk()
    for module in ('temporal', 'replay'):
        subprocess.run([sys.executable, '-B', str(ROOT/module/'check.py')], check=True, cwd=ROOT)
