"""Recompute verification features of cached candidates (after changes to the photometric model)."""
import argparse
from q5.data import list_scenes
from q5.pipeline import reverify_scene
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../participant")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for s in list_scenes(a.data):
        if (a.scenes is None or s["id"] in a.scenes) and os.path.exists(os.path.join(a.cache, f"{s['id']}.pkl")):
            reverify_scene(s, a.cache, workers=a.workers, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
