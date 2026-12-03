import os
from search_engine import HybridSearchEngine

query = 'Which areas are located on the English Channel coast?'

for fusion, alpha in [('rrf', 0.5), ('weighted', 0.5), ('weighted', 0.7)]:
    he = HybridSearchEngine('ExampleDataset',
                            embed_model_name_vl='D:/models/vidore-colqwen2-v1.0',
                            embed_model_name_text='D:/models/bge-m3',
                            fusion=fusion, fusion_alpha=alpha, topk=10)
    res = he.search(query)
    names = [os.path.basename(n['node']['metadata']['file_name']) for n in res['source_nodes'][:5]]
    rank_of_ref = next((i + 1 for i, n in enumerate(res['source_nodes'])
                        if n['node']['metadata']['file_name'].endswith('_11.jpg')), None)
    print(f'{fusion} (alpha={alpha}): kept={len(res["source_nodes"])} ref_page_rank={rank_of_ref} top2={names[:2]}')
