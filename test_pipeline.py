import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import main


class Batch(dict):
    def to(self, device):
        return self


class Processor:
    def __call__(self, images=None, text=None, **kwargs):
        if images is not None:
            return Batch(pixel_values=torch.tensor([[np.asarray(i).mean()] for i in images], dtype=torch.float32))
        return Batch(input_ids=torch.tensor([[float(len(t))] for t in text]))


class Encoder:
    def __call__(self, **kwargs):
        values = next(iter(kwargs.values()))
        return SimpleNamespace(pooler_output=torch.cat([values, torch.ones_like(values)], dim=1))


class Model:
    vision_model = Encoder()
    text_model = Encoder()
    visual_projection = staticmethod(lambda x: x)
    text_projection = staticmethod(lambda x: x)


def test_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'load_model', lambda *args: (Model(), Processor(), 'cpu'))
    videos = tmp_path / 'videos'; videos.mkdir()
    writer = cv2.VideoWriter(str(videos / 'arbitrary.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 4.0, (32, 32))
    assert writer.isOpened()
    for i in range(12):
        writer.write(np.full((32, 32, 3), i * 20, np.uint8))
    writer.release()
    index = tmp_path / 'idx'
    main.index(SimpleNamespace(videos=str(videos), out=str(index), interval=1.0, batch_size=2, model=main.MODEL, revision=main.REVISION))
    meta = json.loads((index / 'metadata.json').read_text())
    assert [row['time_s'] for row in meta['frames']] == [0, 1, 2]
    query = tmp_path / 'input.json'; query.write_text(json.dumps([{'id': 'custom', 'text': 'bright'}]))
    result = tmp_path / 'output.json'
    main.search(SimpleNamespace(index=str(index), queries=str(query), out=str(result), min_score=-1.0))
    answer = json.loads(result.read_text())[0]
    assert answer['id'] == 'custom' and answer['video_id'] == 'arbitrary'
    assert answer['status'] == 'FOUND' and answer['time_s'] in [0, 1, 2]
    assert -1 <= answer['score'] <= 1


def test_crop_views_cover_edges_and_keep_full_frame():
    from PIL import Image
    image = Image.new('RGB', (100, 80))
    image.putpixel((99, 79), (255, 0, 0))
    views = main.image_views(image)
    assert len(views) == 5 and views[0].size == (100, 80)
    assert views[-1].getpixel((views[-1].width - 1, views[-1].height - 1)) == (255, 0, 0)


def test_threshold_preserves_id_and_uses_strict_boundary():
    frame = {'video_id': 'clip', 'time_s': 3.0}
    assert main.answer_for_score('x', frame, 0.249, 0.25) == {'id': 'x', 'status': 'NOT_FOUND'}
    assert main.answer_for_score('y', frame, 0.25, 0.25)['status'] == 'FOUND'


def test_temporal_order_and_video_isolation():
    rows = [{'video_id':'a','time_s':0}, {'video_id':'a','time_s':1},
            {'video_id':'b','time_s':0}, {'video_id':'b','time_s':1}]
    groups = {'a':[0,1], 'b':[2,3]}
    target = np.array([0.9, 0.8, 0.9, 0.1])
    context = np.array([0.1, 0.9, 0.8, 0.1])
    after = main.temporal_scores(target, context, rows, groups, 'after')
    assert np.isneginf(after[0]) and np.isneginf(after[2])
    assert abs(after[1] - (0.65 * 0.8 + 0.35 * 0.1)) < 1e-6
    assert main.parse_temporal('After opening, show a door closed') == ('a door closed', 'opening', 'after')
