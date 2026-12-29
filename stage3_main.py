"""A small persistent CLIP frame index for natural-language video retrieval."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL = 'openai/clip-vit-base-patch32'
REVISION = '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'


def load_model(model_id=MODEL, revision=REVISION):
    device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    processor = CLIPProcessor.from_pretrained(model_id, revision=revision)
    model = CLIPModel.from_pretrained(model_id, revision=revision).to(device).eval()
    return model, processor, device


def unit(tensor):
    return torch.nn.functional.normalize(tensor, dim=-1)


def frames(path, interval):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps):
        raise ValueError(f'Invalid FPS in {path}')
    frame_no, next_time = 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = frame_no / fps
            if timestamp + 1e-8 >= next_time:
                yield timestamp, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                next_time += interval
            frame_no += 1
    finally:
        cap.release()


def image_views(image):
    """Whole image plus four overlapping crops for finer visual details."""
    w, h = image.size
    cw, ch = max(1, round(w * 0.65)), max(1, round(h * 0.65))
    return [image] + [image.crop((x, y, x + cw, y + ch))
                      for y in (0, h - ch) for x in (0, w - cw)]


def index(args):
    start = time.perf_counter()
    model, processor, device = load_model(args.model, args.revision)
    paths = sorted(p for p in Path(args.videos).iterdir() if p.suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv', '.webm'})
    if not paths:
        raise ValueError('No supported video files found')
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError('Video IDs (file stems) must be unique')
    embeddings, rows, batch = [], [], []
    def flush():
        if not batch:
            return
        inputs = processor(images=[view for image in batch for view in image_views(image)], return_tensors='pt').to(device)
        with torch.inference_mode():
            features = model.visual_projection(model.vision_model(**inputs).pooler_output)
            embeddings.append(unit(features).cpu().numpy().reshape(len(batch), 5, -1))
        batch.clear()
    for path in paths:
        for timestamp, image in frames(path, args.interval):
            rows.append({'video_id': path.stem, 'time_s': round(timestamp, 4)})
            batch.append(image)
            if len(batch) >= args.batch_size:
                flush()
        flush()
    if not rows:
        raise ValueError('No frames could be decoded')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'embeddings.npy', np.concatenate(embeddings).astype(np.float32), allow_pickle=False)
    metadata = {'model': args.model, 'revision': args.revision, 'device': device, 'interval_s': args.interval,
                'views_per_frame': 5, 'frame_count': len(rows), 'indexing_seconds': round(time.perf_counter() - start, 3), 'frames': rows}
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps({k: v for k, v in metadata.items() if k != 'frames'}, indent=2))
    print('index_bytes:', sum(p.stat().st_size for p in out.iterdir() if p.is_file()))


def answer_for_score(query_id, frame, score, threshold):
    """Reject only when the best score is strictly below the threshold."""
    if score < threshold:
        return {'id': query_id, 'status': 'NOT_FOUND'}
    return {'id': query_id, 'status': 'FOUND', **frame, 'score': round(float(score), 6)}


def search(args):
    index_dir = Path(args.index)
    metadata = json.loads((index_dir / 'metadata.json').read_text())
    matrix = np.load(index_dir / 'embeddings.npy', allow_pickle=False)
    if matrix.ndim not in (2, 3) or len(matrix) != len(metadata['frames']):
        raise ValueError('Index embeddings and metadata do not match')
    queries = json.loads(Path(args.queries).read_text())
    if not isinstance(queries, list) or any(not isinstance(q, dict) or 'id' not in q or not isinstance(q.get('text'), str) for q in queries):
        raise ValueError('Queries must be an array of objects with id and text')
    if not queries:
        Path(args.out).write_text('[]\n')
        return
    model, processor, device = load_model(metadata['model'], metadata['revision'])
    inputs = processor(text=[q['text'] for q in queries], return_tensors='pt', padding=True, truncation=True).to(device)
    # One warmup followed by a measured query batch, excluding model load.
    def encode():
        with torch.inference_mode():
            return unit(model.text_projection(model.text_model(**inputs).pooler_output)).cpu().numpy()
    encode()
    started = time.perf_counter()
    vectors = encode()
    if matrix.ndim == 2:
        scores = vectors @ matrix.T
    else:
        view_scores = np.einsum('qd,fvd->qfv', vectors, matrix)
        scores = 0.5 * view_scores[:, :, 0] + 0.5 * view_scores[:, :, 1:].max(axis=2)
    elapsed = time.perf_counter() - started
    answers = []
    for query, score_row in zip(queries, scores):
        best = int(np.argmax(score_row))
        frame = metadata['frames'][best]
        answers.append(answer_for_score(query['id'], frame, float(score_row[best]), args.min_score))
    Path(args.out).write_text(json.dumps(answers, indent=2) + '\n')
    print(f'warm_batch_seconds={elapsed:.6f} warm_seconds_per_query={elapsed / len(queries):.6f}')


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('index')
    p.add_argument('--videos', required=True); p.add_argument('--out', required=True)
    p.add_argument('--interval', type=float, default=1.0); p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--model', default=MODEL); p.add_argument('--revision', default=REVISION)
    p.set_defaults(func=index)
    p = sub.add_parser('search')
    p.add_argument('--index', required=True); p.add_argument('--queries', required=True); p.add_argument('--out', required=True)
    p.add_argument('--min-score', type=float, default=0.25, help='reject best score below this value')
    p.set_defaults(func=search)
    args = parser.parse_args()
    if args.command == 'index' and (args.interval <= 0 or args.batch_size <= 0):
        parser.error('interval and batch size must be positive')
    args.func(args)


if __name__ == '__main__':
    main()
