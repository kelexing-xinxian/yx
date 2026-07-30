import sys
import logging
sys.path.insert(0, r'd:\Agent实训\sxxm')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

from src.multiagent.graph import build_multiagent_graph
from src.multiagent.state import create_initial_state
from src.rag.retriever import RAGRetriever

retriever = RAGRetriever()
graph = build_multiagent_graph()

initial_state = create_initial_state(
    question='Air3 如何充电？',
    images=None,
    history=[],
    session_id='test',
)
initial_state['requested_modalities'] = ['text', 'image', 'video']

try:
    final_state = None
    for chunk in graph.stream(initial_state, {"recursion_limit": 50}):
        print('CHUNK:', list(chunk.keys()))
        for node_name, node_state in chunk.items():
            print(f'  NODE: {node_name}')
            print(f'    text_answer length: {len(node_state.get("text_answer", ""))}')
            print(f'    generated_images: {node_state.get("generated_images", [])}')
            print(f'    generated_videos: {node_state.get("generated_videos", [])}')
            print(f'    current_phase: {node_state.get("current_phase", "")}')
            print(f'    error: {node_state.get("error", "")}')
            final_state = node_state
    
    if final_state:
        print('\nFINAL:')
        print(f'  text_answer length: {len(final_state.get("text_answer", ""))}')
        print(f'  formatted_answer length: {len(final_state.get("formatted_answer", ""))}')
        print(f'  generated_images: {final_state.get("generated_images", [])}')
        print(f'  generated_videos: {final_state.get("generated_videos", [])}')
except Exception as e:
    import traceback
    print('EXCEPTION:', e)
    traceback.print_exc()
