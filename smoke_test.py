import os
from search_engine import SearchEngine

query = 'Which areas are located on the English Channel coast?'

print('=== single-modal colqwen2 retrieval ===')
se = SearchEngine(dataset='ExampleDataset', node_dir_prefix='colqwen_ingestion', embed_model_name='D:/models/vidore-colqwen2-v1.0')
res = se.search(query)
for i, node in enumerate(res['source_nodes'][:5]):
    name = os.path.basename(node['node']['metadata'].get('file_name', node['node']['metadata'].get('filename', '')))
    score = node.get('score')
    print(f'top{i+1}: {name}  score={score}')

print('\n=== GMM dynamic retrieval (expect page 11 in kept set) ===')
se.gmm = True
se.input_gmm = 20
res_gmm = se.search(query)
for i, node in enumerate(res_gmm['source_nodes']):
    name = os.path.basename(node['node']['metadata'].get('file_name', node['node']['metadata'].get('filename', '')))
    print(f'kept{i+1}: {name}')
print(f'\nGMM kept {len(res_gmm["source_nodes"])} pages')
