import os
from tqdm import tqdm
from rapidocr_onnxruntime import RapidOCR

dataset_name = 'ViDoSeek'
IMAGE_PATH = f'./data/{dataset_name}/img'
OUTPUT_PATH = f'./data/{dataset_name}/ppocr'
os.makedirs(OUTPUT_PATH, exist_ok=True)

MIN_SCORE = 0.6
SPACE_THRESHOLD = 45
LINE_THRESHOLD = 15

engine = RapidOCR()


def tostr_layout_preserving(result):
    text_boxes = []
    for box, text, score in result:
        if score < MIN_SCORE:
            continue
        center_x = (box[0][0] + box[2][0]) / 2
        center_y = (box[0][1] + box[2][1]) / 2
        text_boxes.append((center_x, center_y, text))

    text_boxes.sort(key=lambda b: (b[1], b[0]))

    merged = []
    prev = None
    for box in text_boxes:
        if prev is not None:
            if abs(box[1] - prev[1]) < LINE_THRESHOLD:
                spaces = max(1, int(abs(box[0] - prev[0]) / SPACE_THRESHOLD))
                merged.append(' ' * spaces)
            else:
                newlines = max(1, int(abs(box[1] - prev[1]) / LINE_THRESHOLD))
                merged.append('\n' * newlines)
        merged.append(box[2])
        prev = box
    return ''.join(merged)


imgs = [f for f in os.listdir(IMAGE_PATH) if f.endswith('.jpg')]
todo = [f for f in imgs if not os.path.exists(os.path.join(OUTPUT_PATH, f.replace('.jpg', '.txt')))]
print(f'{len(imgs)} pages total, {len(todo)} to OCR')

for img in tqdm(todo):
    result, _ = engine(os.path.join(IMAGE_PATH, img))
    text = tostr_layout_preserving(result) if result else ''
    with open(os.path.join(OUTPUT_PATH, img.replace('.jpg', '.txt')), 'w', encoding='utf-8') as f:
        f.write(text)
