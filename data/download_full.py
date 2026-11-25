"""Full-dataset expansion (Nov 24): the whole LARD V2 train split of ArcGIS, Bing, Google Earth and X-Plane
(Flight Simulator is held out as the unseen renderer), plus the whole test split of all 5 renderers.

Validation = the same 10 held-out training airports as before (split_multi.json['val_airports']), for every renderer.
Writes split_full.json; downloads in priority order (train, val, test of the 4 renderers, Flight Simulator test).
Resumable (skips files already on disk); retries with backoff.   Usage: python3 data/download_full.py
"""
import json, os, random, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

HF = 'https://huggingface.co/datasets/DEEL-AI/LARD_V2/resolve/main/'
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_R = ['bingmaps', 'xplane', 'arcgis', 'ges']           # Bing and X-Plane first: mostly on disk already
val_ap = set(json.load(open(f'{HERE}/split_multi.json'))['val_airports'])
csv = lambda r, sp: pd.read_csv(f'{HERE}/m_{r}_{sp}.csv', sep=';', usecols=['image', 'airport'])

split = {}
for r in TRAIN_R:
    t = csv(r, 'train')
    split[f'train_{r}'] = sorted(t[~t.airport.isin(val_ap)].image.unique())
    split[f'val_{r}'] = sorted(t[t.airport.isin(val_ap)].image.unique())
for r in TRAIN_R + ['flsim']:
    split[f'test_{r}'] = sorted(csv(r, 'test').image.unique())
json.dump(split | {'val_airports': sorted(val_ap), 'train_renderers': TRAIN_R, 'held_out': 'flsim'},
          open(f'{HERE}/split_full.json', 'w'), indent=1)


def get(rel):
    out = os.path.join(HERE, rel)
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for k in range(6):
        try:
            urllib.request.urlretrieve(HF + rel, out + '.part'); os.replace(out + '.part', out); return 1
        except Exception:
            time.sleep(min(60, 2 ** k + random.random()))
    return -1


order = [f'train_{r}' for r in TRAIN_R] + [f'val_{r}' for r in TRAIN_R] + [f'test_{r}' for r in TRAIN_R + ['flsim']]
for name in order:
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(get, split[name]))
    print(time.strftime('%m-%d %H:%M'), name, len(split[name]), 'new', res.count(1), 'cached', res.count(0),
          'failed', res.count(-1), flush=True)
print('done', flush=True)
