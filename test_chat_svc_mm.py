import sys
import logging
sys.path.insert(0, r'd:\Agent实训\sxxm')

logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')

from src.core.container import Application
from src.services.chat_service import ChatService

app = Application.get_instance()
svc = ChatService(app)

print('=== Testing ChatService.chat_multi_agent ===')
print('Question: Air3 如何充电？')
print()

last_done = None
all_images = []
all_videos = []

for i, event in enumerate(svc.chat_multi_agent(
    'Air3 如何充电？',
    history=[],
    enable_image_gen=True,
    enable_video_gen=True,
)):
    kind = event.get('event')
    data = event.get('data', {})
    if kind == 'done':
        last_done = data
        print(f'[DONE] answer={len(data.get("answer",""))} chars')
        print(f'       image_gallery (from done.data): {data.get("image_gallery")}')
        print(f'       video_gallery (from done.data): {data.get("video_gallery")}')
        r = data.get('result', {})
        print(f'       result.images: {r.get("images")}')
        print(f'       result.charts: {r.get("charts")}')
        print(f'       result.videos: {r.get("videos")}')
        print(f'       modalities: {r.get("modalities")}')
    elif kind == 'image':
        g = data.get('image_gallery', [])
        all_images = g
        print(f'[IMAGE] gallery now: {g}')
    elif kind == 'video':
        v = data.get('video_gallery', [])
        all_videos = v
        print(f'[VIDEO] gallery now: {v}')
    elif kind == 'token':
        if i % 20 == 0:
            print(f'[TOKEN] stream chunk, answer_len={len(data.get("partial_answer",""))}')
    elif kind in ('agent_step', 'status', 'sources', 'audio'):
        pass
    else:
        print(f'[{kind.upper()}] keys={list(data.keys())}')

print()
print('=== Summary ===')
print(f'Streamed image gallery count: {len(all_images)}')
print(f'Streamed video gallery count: {len(all_videos)}')
if last_done:
    final_ig = last_done.get('image_gallery', [])
    final_vg = last_done.get('video_gallery', [])
    print(f'Done.data.image_gallery count: {len(final_ig)} -> {final_ig}')
    print(f'Done.data.video_gallery count: {len(final_vg)} -> {final_vg}')
