# Benchmark results

One JSON per machine, written by `python benchmarks/bench.py --output benchmarks/measured/<name>.json`.

`baseline-52930d9-192-cpu-f64.json` is the one number that script cannot produce: the
192×192×192 float64 denoise of commit 52930d9 (before the CPU path was parallelised across
directions), measured with `shearlet3d benchmark` on the same i7-14700F.

