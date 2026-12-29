"""A small persistent CLIP frame index for natural-language video retrieval."""
import argparse
import json
import time
import re
from collections import OrderedDict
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


def parse_temporal(text):
    """Return requested event, context event, and context order for common English forms."""
    match = re.match(r"^\s*(after|before)\s+(.+?),\s*(?:show|find)?\s*(.+)$", text, re.I)
    if match:
        return match.group(3), match.group(2), match.group(1).lower()
    match = re.match(r"^(.+?)\s+(after|before)\s+(.+)$", text, re.I)
    if match:
        return match.group(1), match.group(3), match.group(2).lower()
    return text, None, None


class SearchEngine:
    def __init__(self, index_dir, cache_size=256):
        root = Path(index_dir)
        self.metadata = json.loads((root / 'metadata.json').read_text())
        self.matrix = np.load(root / 'embeddings.npy', allow_pickle=False)
        self.rows = self.metadata['frames']
        if self.matrix.ndim not in (2, 3) or len(self.matrix) != len(self.rows):
            raise ValueError('Index embeddings and metadata do not match')
        self.model, self.processor, self.device = load_model(self.metadata['model'], self.metadata['revision'])
        self.cache, self.cache_size = OrderedDict(), cache_size
        self.groups = {}
        for i, row in enumerate(self.rows):
            self.groups.setdefault(row['video_id'], []).append(i)
        for key in self.groups:
            self.groups[key].sort(key=lambda i: self.rows[i]['time_s'])

    def encode(self, text):
        if text in self.cache:
            self.cache.move_to_end(text)
            return self.cache[text]
        inputs = self.processor(text=[text], return_tensors='pt', padding=True, truncation=True).to(self.device)
        with torch.inference_mode():
            features = self.model.text_projection(self.model.text_model(**inputs).pooler_output)
            vector = unit(features).cpu().numpy()[0]
        if self.cache_size:
            self.cache[text] = vector
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return vector

    def score(self, text):
        vector = self.encode(text)
        if self.matrix.ndim == 2:
            return self.matrix @ vector
        scores = np.einsum('fvd,d->fv', self.matrix, vector)
        return 0.5 * scores[:, 0] + 0.5 * scores[:, 1:].max(axis=1)

    def query(self, query, threshold=0.25):
        target, context, order = parse_temporal(query['text'])
        target_scores = self.score(target)
        if context:
            context_scores = self.score(context)
            target_scores = temporal_scores(target_scores, context_scores, self.rows, self.groups, order)
        best = int(np.argmax(target_scores))
        return answer_for_score(query['id'], self.rows[best], float(target_scores[best]), threshold)


def temporal_scores(target, context, rows, groups, order):
    """Combine target with best earlier/later context in the same video; strict time order."""
    result = np.full(len(rows), -np.inf, dtype=np.float32)
    for indices in groups.values():
        for pos, idx in enumerate(indices):
            t = rows[idx]['time_s']
            candidates = [j for j in indices if (rows[j]['time_s'] < t if order == 'after' else rows[j]['time_s'] > t)]
            if candidates:
                result[idx] = 0.65 * target[idx] + 0.35 * float(np.max(context[candidates]))
    return result


def search(args):
    queries = json.loads(Path(args.queries).read_text())
    if not isinstance(queries, list) or any(not isinstance(q, dict) or 'id' not in q or not isinstance(q.get('text'), str) for q in queries):
        raise ValueError('Queries must be an array of objects with id and text')
    if not queries:
        Path(args.out).write_text('[]\n'); return
    engine = SearchEngine(args.index)
    answers = [engine.query(q, args.min_score) for q in queries]
    Path(args.out).write_text(json.dumps(answers, indent=2) + '\n')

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
