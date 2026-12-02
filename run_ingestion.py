import sys
from ingestion import Ingestion

mode = sys.argv[1]  # 'bge' or 'colqwen'
dataset_dir = './data/ViDoSeek'

if mode == 'colqwen':
    ing = Ingestion(dataset_dir, input_prefix='img',
                    output_prefix='colqwen_ingestion',
                    embed_model_name='D:/models/vidore-colqwen2-v1.0')
elif mode == 'bge':
    ing = Ingestion(dataset_dir, input_prefix='ppocr',
                    output_prefix='bge_ingestion',
                    embed_model_name='D:/models/bge-m3')
else:
    raise SystemExit('usage: python run_ingestion.py [bge|colqwen]')

ing.workers = 1
ing.ingestion_multi_session()
print(mode, 'ingestion done')
