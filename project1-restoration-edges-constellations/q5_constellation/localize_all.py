"""Run localisation for the given scenes (default: all) and cache the candidates."""
import argparse, os, sys
from q5.data import list_scenes
from q5.pipeline import localize_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../participant")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    scenes = [s for s in list_scenes(a.data) if a.scenes is None or s["id"] in a.scenes]
    for s in scenes:
        localize_scene(s, a.cache, workers=a.workers, force=a.force, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
