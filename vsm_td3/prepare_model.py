"""Fetch the exact upstream files or import an offline checkout, then verify them."""
from pathlib import Path
import argparse
import hashlib
import urllib.request
import shutil

COMMIT = '73495ab06faa49639c3d0a2c7abcde6b6f45223d'
ROOT = Path(__file__).resolve().parent / 'model'
URL = f'https://raw.githubusercontent.com/uhyogo-epa/GFM-deceleration/{COMMIT}/'
parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, help='local GFM-deceleration directory')
args = parser.parse_args()
for line in Path(__file__).with_name('model.sha256').read_text().splitlines():
    digest, name = line.split()
    target = ROOT / name
    if args.source:
        data = (args.source / name).read_bytes()
    elif target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
        continue
    else:
        with urllib.request.urlopen(URL + name, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected upstream content: {name}')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
# Same physical equations. Cache the scalar to avoid Dict lookups in the ODE.
shutil.copytree(ROOT/'models', ROOT/'fast', dirs_exist_ok=True)
path = ROOT/'fast/gfm_dynamics.jl'
key = 'STUDY["network"]["command_norm_regularizer"]'
path.write_text(f'const REGULARIZER = Float64({key})\n'+path.read_text().replace(key,'REGULARIZER'))
print('Verified upstream model:', COMMIT)
