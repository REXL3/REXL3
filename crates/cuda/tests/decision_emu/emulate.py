#!/usr/bin/env python3
"""Compile the Nemotron Decision kernel sources as host C++ and run them (see README.md in this directory).

  python3 emulate.py --out DIR [--cxx c++]

For each csrc/decision_*.cu: the launch statements `kernel<<<grid, threads, shared, stream>>>(args);` are rewritten to
`gb_emu::launch(grid, threads, shared, stream, [&] { kernel(args); });` and nothing else is touched; the file is then
compiled as C++17 (the standard nvcc builds it with) against the stand-in headers here, with floating-point
contraction off (the kernels are built with `--fmad=false`). `driver.cpp` calls the launchers and writes
DIR/tape.bin. Standard library only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSRC = HERE.parents[1] / "csrc"
KERNELS = ["decision_glue.cu", "decision_rope.cu", "decision_attn.cu"]


def matching(text: str, open_at: int) -> int:
    """The index of the parenthesis that closes the one at `open_at`."""
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unbalanced parentheses in a kernel launch")


def rewrite_launches(text: str) -> tuple[str, int]:
    out, at, count = [], 0, 0
    while True:
        i = text.find("<<<", at)
        if i < 0:
            out.append(text[at:])
            return "".join(out), count
        name_start = i
        while name_start > 0 and (text[name_start - 1].isalnum() or text[name_start - 1] == "_"):
            name_start -= 1
        j = text.index(">>>", i)
        config = text[i + 3 : j]
        open_at = j + 3
        if text[open_at] != "(":
            raise ValueError("a kernel launch is not followed by its arguments")
        close_at = matching(text, open_at)
        name = text[name_start:i]
        call = f"{name}{text[open_at : close_at + 1]}"
        out.append(text[at:name_start])
        out.append(f"gb_emu::launch({config}, [&] {{ {call}; }})")
        at = close_at + 1
        count += 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--cxx", default="c++")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    flags = ["-std=c++17", "-O1", "-ffp-contract=off", "-pthread", "-Wno-unknown-pragmas", "-I", str(HERE), "-I", str(CSRC)]
    objects = []
    for kernel in KERNELS:
        text, launches = rewrite_launches((CSRC / kernel).read_text())
        if launches == 0:
            raise SystemExit(f"{kernel}: no kernel launch found")
        source = out / (kernel + ".cpp")
        source.write_text(f'#include "cuda_fp16.h"\n{text}')
        obj = out / (kernel + ".o")
        subprocess.run([args.cxx, *flags, "-c", str(source), "-o", str(obj)], check=True)
        objects.append(str(obj))
        print(f"{kernel}: {launches} launches, compiled as host C++", flush=True)
    driver = out / "driver"
    subprocess.run([args.cxx, *flags, str(HERE / "driver.cpp"), *objects, "-o", str(driver)], check=True)
    subprocess.run([str(driver), str(out / "tape.bin")], check=True)
    print(f"wrote {out / 'tape.bin'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
