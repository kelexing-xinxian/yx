import sys
sys.path.insert(0, r'd:\Agent实训\sxxm')
from src.multiagent.manager import MultiAgentManager
from src.rag.retriever import RAGRetriever

mgr = MultiAgentManager(retriever=RAGRetriever())
try:
    for i, event in enumerate(mgr.ask_stream('Air3 如何充电？')):
        ev = event.get('event')
        print(f'EVENT {i}: {ev}')
        if ev in ('error',):
            print('  DATA:', event.get('data'))
        if i > 80:
            print('too many events, breaking')
            break
except Exception as e:
    import traceback
    traceback.print_exc()
