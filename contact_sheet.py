"""Create a labelled sheet for retrieval outputs; original videos remain local."""
import argparse
import json
from pathlib import Path
import cv2
from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser()
p.add_argument('--videos', required=True)
p.add_argument('--answers', required=True)
p.add_argument('--out', default='contact_sheet.jpg')
a = p.parse_args()
answers = json.loads(Path(a.answers).read_text())
paths = {x.stem: x for x in Path(a.videos).iterdir() if x.suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv', '.webm'}}
if len(paths) != len([x for x in Path(a.videos).iterdir() if x.suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv', '.webm'}]):
    raise ValueError('Duplicate video IDs')
width, height = 480, 310
sheet = Image.new('RGB', (width * 2, height * ((len(answers) + 1) // 2)), 'white')
draw = ImageDraw.Draw(sheet)
for n, answer in enumerate(answers):
    if answer['status'] == 'NOT_FOUND':
        x, y = (n % 2) * width, (n // 2) * height
        draw.text((x + 8, y + 8), f"{answer['id']} | NOT_FOUND", fill='black')
        continue
    cap = cv2.VideoCapture(str(paths[answer['video_id']]))
    cap.set(cv2.CAP_PROP_POS_MSEC, answer['time_s'] * 1000)
    ok, frame = cap.read(); cap.release()
    if not ok:
        raise ValueError(f"Could not read frame for {answer['id']}")
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image.thumbnail((width - 16, height - 50))
    x, y = (n % 2) * width, (n // 2) * height
    sheet.paste(image, (x + 8, y + 8))
    draw.text((x + 8, y + height - 34), f"{answer['id']} | {answer['video_id']} | {answer['time_s']:.2f}s", fill='black')
sheet.save(a.out, quality=90)
