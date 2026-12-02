import json

path = 'data/ExampleDataset/colqwen_ingestion/00a76e3a9a36255616e2dc14a6eb5dde598b321f_11.node'
d = json.load(open(path, encoding='utf-8'))
n = d[0] if isinstance(d, list) else d
emb = n['embedding']
print('node 文件的字段:', list(n.keys()))
print('embedding: 一维浮点数组, 共 %d 个数字 = %d 个向量 x 128 维' % (len(emb), len(emb) // 128))
print('image_path:', n.get('image_path'))
print('前 5 个数字:', [round(x, 3) for x in emb[:5]])
