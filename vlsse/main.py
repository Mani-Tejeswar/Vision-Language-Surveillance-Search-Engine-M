import os
import argparse
import sys
import logging
from tqdm import tqdm
import numpy as np
from datetime import datetime

# Adjust path to access config
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from modules.pipeline import Pipeline

def setup_logging():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def process_video(video_path: str):
    pipeline = Pipeline()
    pipeline.process_video(video_path)

def search_query(query: str, k: int = 5):
    engine = SearchEngine()
    results = engine.search(query, k)
    
    print(f"\nResults for '{query}':")
    seen_tracks = set()
    
    for i, (meta, score) in enumerate(results):
        track_id = meta.get('track_id', 'Unknown')
        # Deduplicate results by track ID for cleaner output
        if track_id != 'Unknown':
             if track_id in seen_tracks:
                 continue
             seen_tracks.add(track_id)

        print(f"Match: Score {score:.3f} | Track ID: #{track_id} | Time: {meta['timestamp']:.2f}s")
        print(f"   Image: {meta['crop_path']}")

if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser(description="VLSSE 2.0 CLI")
    subparsers = parser.add_subparsers(dest="command")

    # Process command
    proc_parser = subparsers.add_parser("process", help="Process a video file")
    proc_parser.add_argument("video_path", help="Path to video file")
    proc_parser.add_argument("--camera", default="CAM_01", help="Camera identifier")

    # Search command
    search_parser = subparsers.add_parser("search", help="Search using text query")
    search_parser.add_argument("query", help="Text query (e.g., 'man in red shirt')")
    search_parser.add_argument("--k", type=int, default=10, help="Number of results")

    args = parser.parse_args()

    if args.command == "process":
        pipeline = Pipeline()
        pipeline.process_video(args.video_path, camera_id=args.camera)
    elif args.command == "search":
        search_query(args.query, args.k)
    else:
        parser.print_help()
