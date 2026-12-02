import os
from pypdf import PdfReader

pdf_dir = 'data/vidoseek_raw/extracted/pdf'
files = [f for f in os.listdir(pdf_dir) if f.endswith('.pdf')]
total = 0
for f in files:
    try:
        total += len(PdfReader(os.path.join(pdf_dir, f)).pages)
    except Exception as e:
        print('bad pdf:', f, e)
print('PDF 数:', len(files), '| 总页数:', total, '| 平均:', round(total / len(files), 1))
