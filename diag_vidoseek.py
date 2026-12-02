import requests

r = requests.get('https://hf-mirror.com/api/datasets/autumncc/ViDoSeek', timeout=30)
print('status', r.status_code)
d = r.json()
files = sorted(d.get('siblings', []), key=lambda s: s['rfilename'])
for s in files:
    print(' ', s['rfilename'])
