# Contributing to godzilla-llama.cpp

Thanks for contributing to `godzilla-llama.cpp`. Keep changes focused, verifiable on hardware, and backed by reproducible proof.

## Authorship and Accountability

- Commits and pull requests carry human authorship only. Do not include AI disclosure lines, `Co-authored-by` trailers, or `Assisted-by` trailers.
- Every behavior or performance change must include the exact command run and measured output on the target hardware or live endpoint.

## Setup and Verification

1. Clone and build for Linux CUDA (`sm_86`):
   ```bash
   cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
   cmake --build build-cuda --target llama-server -j$(nproc)
   ```
2. Run the live integration gate (requires local serving daemons):
   ```bash
   bun test tools/shin-live-gate.test.ts
   ```
3. Run the `vision-cpi` suite:
   ```bash
   cd tools/vision-cpi && bun test ./cpi.test.ts
   ```

## Pull Request Process

- Keep diffs scoped to a single feature, fix, or verified port.
- Prefer additive forward changes and explicit kill switches over deleting working code paths.
- Include before/after benchmark numbers (`tok/s`, acceptance rate, VRAM delta) for kernel or speculative decoding changes.
- Verify no local fleet configs, private IPs, or secrets are staged before opening a PR.
