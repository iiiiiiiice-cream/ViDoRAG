import requests

BASE = 'https://hf-mirror.com/vidore/colqwen2-v1.0/resolve/main/'
OUT = 'D:/models/vidore-colqwen2-v1.0/'

for fname in ['adapter_config.json', 'adapter_model.safetensors']:
    print('downloading', fname)
    with requests.get(BASE + fname, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get('content-length', 0))
        done = 0
        with open(OUT + fname, 'wb') as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f'\r  {done/1048576:.1f}/{total/1048576:.1f}MB', end='')
    print()
print('adapter files done')
