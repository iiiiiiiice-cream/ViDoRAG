import requests, json, struct

base = 'https://hf-mirror.com/vidore/colqwen2-v1.0-hf/resolve/main/'
cfg = requests.get(base + 'config.json', timeout=30).json()
print('model_type:', cfg.get('model_type'), '| arch:', cfg.get('architectures'))
print('top keys:', sorted(cfg.keys())[:15])

r = requests.get(base + 'model.safetensors', headers={'Range': 'bytes=0-8'}, timeout=30)
hlen = struct.unpack('<Q', r.content)[0]
print('header len:', hlen)
r2 = requests.get(base + 'model.safetensors', headers={'Range': f'bytes=8-{8 + hlen}'}, timeout=60)
hdr = json.loads(r2.content)
names = [k for k in hdr.keys() if k != '__metadata__']
print('n tensors:', len(names))
print('first keys:', names[:6])
print('has custom_text_proj:', any('custom_text_proj' in n for n in names))
print('visual prefix sample:', [n for n in names if 'visual' in n][:3])
