"""tools/package - the prebuilt engine packages (PLAN-migration P11 item 6, D-014/D-015).

A prebuilt engine package is one finished stock build dir's engines, packed for machines that should not compile
anything: the engine binaries + the libraries they load + strata-device, a manifest (build stamp, arch list,
toolchain, sha256 per file), packed as .tar.zst (Linux/macOS) or .zip (Windows).  build_package.py is the packager
(the build/CI side); saguaro.py's install_engine_package is the install side (verify the manifest + hashes, unpack
into the engine dir, record it the way a local build is recorded so --update and the build-stamp check treat it the
same).  There is no download URL and no CI upload in this step (step 2 adds them).

This file exists so the folder is a package (the release check's ONE `unittest discover` command sees a folder with
an __init__.py, C2).  build_package.py runs on its own too: `python3 tools/package/build_package.py <build dir>`.
CPU only: no GPU, no engine, no nvidia-smi - it reads a build dir and writes an archive.
"""
