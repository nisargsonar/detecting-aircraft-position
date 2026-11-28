"""Download the LARD V2 label/metadata CSVs (10 files, ~42 MB) into data/m_<renderer>_<split>.csv.
Usage: python3 data/get_metadata.py"""
import os, urllib.request

HF = 'https://huggingface.co/datasets/DEEL-AI/LARD_V2/resolve/main/'
HERE = os.path.dirname(os.path.abspath(__file__))
for r in ['bingmaps', 'xplane', 'arcgis', 'ges', 'flsim']:
    for sp in ['train', 'test']:
        out = os.path.join(HERE, f'm_{r}_{sp}.csv')
        if not os.path.exists(out):
            urllib.request.urlretrieve(f'{HF}metadata_{r}_{sp}.csv', out)
        print(out, os.path.getsize(out))
