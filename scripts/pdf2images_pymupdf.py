import os
from tqdm import tqdm
import fitz

root_path = './data/ViDoSeek'
pdf_path = os.path.join(root_path, 'pdf')
img_path = os.path.join(root_path, 'img')
os.makedirs(img_path, exist_ok=True)

files = [f for f in os.listdir(pdf_path) if f.endswith('.pdf')]
for filename in tqdm(files):
    stem = filename.split('.pdf')[0]
    doc = fitz.open(os.path.join(pdf_path, filename))
    for i, page in enumerate(doc):
        idx = i + 1
        out = os.path.join(img_path, f'{stem}_{idx}.jpg')
        if os.path.exists(out):
            continue
        pix = page.get_pixmap(dpi=200)
        pix.save(out)
    doc.close()
print('done, total imgs:', len(os.listdir(img_path)))
