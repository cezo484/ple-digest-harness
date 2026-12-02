# artifacts/

This directory will hold the harness outputs on the 29 public dev tasks,
exported by `uv run python eval/run.py` and validated by
`uv run python -m kit artifacts` (at most 512 MiB, at most 10,000 files,
no Git LFS, no symlinks).

Status: not yet generated. The current build machine has no Docker daemon,
which `eval/run.py` requires. The harness code, protocol tests, and the
Writeup draft are complete; dev-set generation is the remaining step
before submission.
