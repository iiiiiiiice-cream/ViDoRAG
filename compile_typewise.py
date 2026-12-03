import json
import os

RES = 'data/ViDoSeek/results'
configs = [
    ('visual colqwen2', 'base_retrieval_colqwen_eval_type_wise.json'),
    ('text bge-m3', 'base_retrieval_bge_eval_type_wise.json'),
    ('gmm-union(paper)', 'dynamic_hybird_retrieval_D--models-vidore-colqwen2-v1.0_D--models-bge-m3_eval_type_wise.json'),
    ('rrf', 'fusion_rrf_a0.5_D--models-vidore-colqwen2-v1.0_D--models-bge-m3_eval_type_wise.json'),
    ('weighted a=0.5', 'fusion_weighted_a0.5_D--models-vidore-colqwen2-v1.0_D--models-bge-m3_eval_type_wise.json'),
    ('weighted a=0.7', 'fusion_weighted_a0.7_D--models-vidore-colqwen2-v1.0_D--models-bge-m3_eval_type_wise.json'),
]

metrics = ['Recall@1', 'Recall@5', 'Recall@10']
groups = ['single_hop', 'multi_hop', 'text', '2d_layout', 'chart', 'table']

all_data = {}
for name, fname in configs:
    path = os.path.join(RES, fname)
    if not os.path.exists(path):
        print('MISSING', fname)
        continue
    all_data[name] = json.load(open(path, encoding='utf-8-sig'))

for g in groups:
    print(f'\n=== {g} ===')
    header = f'{"config":<20}' + ''.join(f'{m:<12}' for m in metrics)
    print(header)
    for name in all_data:
        d = all_data[name].get(g)
        if d is None:
            print(f'{name:<20} -')
            continue
        row = f'{name:<20}' + ''.join(f'{d[m]*100:<12.1f}' for m in metrics)
        print(row)
