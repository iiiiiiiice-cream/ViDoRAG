import requests

BASE = 'https://hf-mirror.com/datasets/autumncc/ViDoSeek/resolve/main/'
for f in ['vidoseek_pdf_document.zip', 'slidevqa_pdf_document.zip', 'vidoseek.json']:
    try:
        r = requests.get(BASE + f, headers={'Range': 'bytes=0-0'}, timeout=30)
        cr = r.headers.get('content-range', '?')
        print('hf-mirror', f, r.status_code, cr)
    except Exception as e:
        print('hf-mirror', f, 'failed:', e)

for ns in ['autumncc', 'iic', 'modelscope']:
    url = f'https://modelscope.cn/api/v1/datasets/{ns}/ViDoSeek'
    r = requests.get(url, timeout=15)
    if r.status_code == 200:
        print('ModelScope found:', ns + '/ViDoSeek')
        break
else:
    print('ModelScope: not found under tried namespaces')
