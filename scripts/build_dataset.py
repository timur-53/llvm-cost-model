#!/usr/bin/env python3
"""Compile C files to IR, split into functions, run each pass, record features + instruction-count change.

Usage: python scripts/build_dataset.py corpus/ data/dataset.csv [--max-files N]
Requires clang, opt, llvm-extract, llvm-dis on PATH (or set LLVM_BIN).
"""
import argparse, csv, os, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from features import extract, instruction_count, FEATURE_NAMES

BIN = os.environ.get("LLVM_BIN", "")
def tool(n): return os.path.join(BIN, n) if BIN else n

# Candidate passes: label -> opt pipeline. Each is applied to the *prepared* IR (see --prep).
# The label we record is the relative change in instruction count: (before - after) / before.
# Positive = code shrank, negative = code grew (e.g. loop-rotate duplicates the loop header on purpose).
PASSES = {
    "instcombine": "instcombine",
    "simplifycfg": "simplifycfg",
    "early-cse": "early-cse",
    "gvn": "gvn",
    "jump-threading": "jump-threading",
    "sccp": "sccp",
    "rotate+licm": "loop-mssa(loop-rotate,licm)",
    "rotate+indvars": "loop-simplify,loop(loop-rotate,indvars,loop-deletion)",
    "unroll-full": "loop-simplify,lcssa,loop-unroll-full",
    "O1": "default<O1>",
    "O3": "default<O3>",
}
DEF_RE = re.compile(r"^define .*?@([\w.$\-]+)\(", re.M)


def sdk_flags():
    """On macOS, Homebrew's clang needs the SDK path to find system headers like <stdio.h>."""
    if sys.platform != "darwin":
        return []
    try:
        path = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True).stdout.strip()
        return ["-isysroot", path] if path else []
    except FileNotFoundError:
        return []


def run(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode == 0, p.stdout
    except subprocess.TimeoutExpired:
        return False, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus"); ap.add_argument("out")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--prep", default="mem2reg", help="pass pipeline applied first to every function (the starting point)")
    a = ap.parse_args()
    files = sorted(Path(a.corpus).rglob("*.c"))
    if a.max_files:
        files = files[: a.max_files]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows, ok_files, tmp, failed = [], 0, Path(tempfile.mkdtemp()), {}
    for i, src in enumerate(files, 1):
        ll = tmp / "m.ll"
        ok, _ = run([tool("clang"), "-O0", "-Xclang", "-disable-O0-optnone", "-S", "-emit-llvm",
                     "-w", *sdk_flags(), "-I", str(src.parent), str(src), "-o", str(ll)])
        if not ok:
            continue
        ok_files += 1
        for fn in DEF_RE.findall(ll.read_text()):
            f_ll = tmp / "f.ll"
            ok, _ = run([tool("llvm-extract"), f"--func={fn}", "-S", str(ll), "-o", str(f_ll)])
            if not ok:
                continue
            ok, base_text = run([tool("opt"), f"-passes={a.prep}", "-S", str(f_ll)])
            if not ok:
                continue
            f_ll.write_text(base_text)
            feats = extract(base_text)
            n0 = instruction_count(base_text)
            if feats is None or n0 < 5:
                continue
            row = {"file": str(src), "function": fn, **feats}
            good = True
            for name, pipeline in PASSES.items():
                p = name
                ok, out = run([tool("opt"), f"-passes={pipeline}", "-S", str(f_ll)])
                if not ok and name == "instcombine":
                    # some LLVM builds abort on instcombine's fixpoint check; retry without it
                    ok, out = run([tool("opt"), "-passes=instcombine<no-verify-fixpoint>", "-S", str(f_ll)])
                if not ok:
                    failed[p] = failed.get(p, 0) + 1
                    good = False
                    break
                n1 = instruction_count(out)
                row[f"red_{name}"] = (n0 - n1) / n0
            if good:
                rows.append(row)
        if i % 25 == 0:
            print(f"[{i}/{len(files)}] files, {ok_files} compiled, {len(rows)} functions", flush=True)
    if failed:
        print("WARNING: these pass pipelines failed on some functions (those functions were skipped):", failed)
    if not rows:
        sys.exit("No data produced. Check that clang/opt are on PATH and the pass names are valid for your LLVM version.")
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(rows)} functions from {ok_files} files -> {a.out}")


if __name__ == "__main__":
    main()
