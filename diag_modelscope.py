import requests

for repo in ['Robin021/colqwen2-v1.0-merged', 'vidore/colqwen2-base']:
    url = f'https://modelscope.cn/api/v1/models/{repo}/repo/files?Recursive=true'
    r = requests.get(url, timeout=30)
    print('===', repo, 'status', r.status_code)
    if r.status_code != 200:
        continue
    files = r.json()['Data']['Files']
    for f in files:
        print(f"  {f['Path']}  {f.get('Size', 0) // 1048576}MB")
