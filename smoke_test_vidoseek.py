import json
import time
from search_engine import SearchEngine

data = json.load(open('data/ViDoSeek/rag_dataset.json', encoding='utf-8'))['examples']
samples = [data[0], data[100]]

t0 = time.time()
se = SearchEngine(dataset='ViDoSeek', node_dir_prefix='colqwen_ingestion',
                  embed_model_name='D:/models/vidore-colqwen2-v1.0')
print('engine loaded in %.1fs' % (time.time() - t0))

for s in samples:
    t1 = time.time()
    res = se.search(s['query'])
    dt = time.time() - t1
    names = []
    for n in res['source_nodes'][:5]:
        meta = n['node']['metadata']
        names.append((meta.get('file_name') or meta.get('filename') or '').split('/')[-1])
    print('\nQ:', s['query'][:70])
    print('ref: %s page %s' % (s['meta_info']['file_name'][:20], s['meta_info']['reference_page']))
    for i, n in enumerate(names):
        print('  top%d: page %s' % (i + 1, n.split('_')[-1].split('.')[0]))
    print('search took %.2fs' % dt)
