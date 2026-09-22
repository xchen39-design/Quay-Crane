#!/usr/bin/env python3
"""Run or analyze canonical publication experiments from a clean checkout."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.publication import FAMILIES, run_family

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for family in FAMILIES:
        parser.add_argument("--"+family,action="store_true")
    parser.add_argument("--all",action="store_true")
    parser.add_argument("--analyze",action="store_true")
    parser.add_argument("--output",type=Path,default=Path("runs/canonical"))
    args = parser.parse_args()
    import os
    os.chdir(ROOT)
    selected = [f for f in FAMILIES if args.all or getattr(args,f.replace("-","_"))]
    if not selected and not args.analyze: parser.error("select a family, --all, or --analyze")
    for family in selected: run_family(family,args.output)
    if args.analyze or selected:
        from experiments.publication_analysis import analyze
        analyze(args.output)

if __name__ == "__main__": main()
