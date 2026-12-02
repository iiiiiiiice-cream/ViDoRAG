import json
from collections import Counter

d = json.load(open('data/vidoseek_raw/vidoseek.json', encoding='utf-8'))
examples = d['examples'] if isinstance(d, dict) else d
print('query 总数:', len(examples))

docs = Counter(ex['meta_info']['file_name'] for ex in examples)
print('涉及的 PDF 文档数:', len(docs))

qt = Counter(ex['meta_info'].get('query_type', '?') for ex in examples)
st = Counter(ex['meta_info'].get('source_type', '?') for ex in examples)
print('query_type 分布:', dict(qt))
print('source_type 分布:', dict(st))

n_query_per_doc = Counter(docs.values())
print('每篇文档的 query 数分布:', dict(sorted(n_query_per_doc.items())))

top = docs.most_common(10)
print('query 最多的 10 篇:')
for name, c in top:
    print(f'  {name}: {c} 条')
