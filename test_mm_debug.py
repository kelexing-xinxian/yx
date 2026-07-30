import sys
import logging
sys.path.insert(0, r'd:\Agent实训\sxxm')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

from src.multiagent.manager import MultiAgentManager
from src.rag.retriever import RAGRetriever

mgr = MultiAgentManager(retriever=RAGRetriever())

events = []
try:
    for i, event in enumerate(mgr.ask_stream('Air3 如何充电？')):
        events.append(event)
        ev = event.get('event')
        data = event.get('data', {})
        print(f'EVENT {i}: {ev}')
        if ev == 'done':
            result = data.get('result', {})
            print(f'  answer length: {len(result.get("answer", ""))}')
            print(f'  text_answer length: {len(result.get("text_answer", ""))}')
            print(f'  images: {result.get("images", [])}')
            print(f'  videos: {result.get("videos", [])}')
            print(f'  fallback_used: {result.get("fallback_used")}')
            print(f'  error: {result.get("error", "")}')
        elif ev in ('token',):
            print(f'  text: {data.get("text", "")[:50]}')
        elif ev in ('image', 'video', 'audio'):
            print(f'  path: {data.get("path", "")}')
        elif ev == 'error':
            print(f'  message: {data.get("message", "")}')
        if i > 100:
            print('too many events, breaking')
            break
except Exception as e:
    import traceback
    print('EXCEPTION:', e)
    traceback.print_exc()

print('\n--- Total events:', len(events))
