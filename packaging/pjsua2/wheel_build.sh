#!/bin/bash
# Build the pjsua2 wheel that voice-agent depends on.
#
# PyPI has no pjsua2 wheel, so the 'pjsua2 wheel' workflow builds the wheel
# and attaches the wheel to a release of voice-agent. The script leaves out
# every part of PJSIP that voice-agent does not use (video, sound devices, TLS,
# and every codec except G.711), so that the wheel links only to libraries that
# macOS provides.
#
# Usage: wheel_build.sh <source folder> <output folder>
#   <source folder>: a new folder, for the source of PJSIP
#   <output folder>: the folder that receives the wheel, and the source that
#     the GNU General Public License asks for beside the wheel
#
# Needs git, swig, the Xcode command line tools, and a `python3` in PATH that
# has the setuptools and wheel packages. The wheel works only with the Python
# minor version of that `python3`.
#
# After a change to this folder, raise WHEEL_BUILD in
# .github/workflows/pjsua2-wheel.yml, and then name the new release in
# pyproject.toml.
set -euo pipefail

# The commit of the tag 2.18 of https://github.com/pjsip/pjproject.
commit=bd4a7189d83d94237b6f42f3b8274664dbe6ff94

packaging=$(cd "$(dirname "$0")" && pwd)
source=$1
mkdir -p "$2"
output=$(cd "$2" && pwd)

# mlx needs macOS 14, so no older macOS can run voice-agent.
export MACOSX_DEPLOYMENT_TARGET=14.0
export ARCHFLAGS="-arch arm64"
# NDEBUG turns a failed assertion into an error that Python receives. Without
# NDEBUG, a failed assertion ends the whole daemon.
export CFLAGS="-O2 -fPIC -DNDEBUG"
export CXXFLAGS="$CFLAGS"

git init --quiet "$source"
cd "$source"
git fetch --quiet --depth 1 https://github.com/pjsip/pjproject.git "$commit"
git checkout --quiet FETCH_HEAD
# The source as published, before the patches.
git archive --prefix=pjproject-2.18/ --output="$output/pjproject-2.18.tar.gz" \
    FETCH_HEAD
cp COPYING "$packaging"/* "$output/"
git apply "$packaging"/*.patch
cp "$packaging/config_site.h" pjlib/include/pj/config_site.h

./configure --disable-video --disable-sound --disable-ssl --disable-upnp \
    --disable-speex-aec --disable-speex-codec --disable-l16-codec \
    --disable-gsm-codec --disable-g722-codec --disable-g7221-codec \
    --disable-ilbc-codec --disable-opencore-amr --disable-silk \
    --disable-opus --disable-bcg729 --disable-lyra --disable-libsrtp \
    --disable-libyuv --disable-libwebrtc --disable-sdl --disable-ffmpeg \
    --disable-openh264 --disable-vpx
make dep
make -j"$(sysctl -n hw.ncpu)"
make -C pjsip-apps/src/swig/python wheel

wheel=$(ls pjsip-apps/src/swig/python/dist/*.whl)
unzip -q -o "$wheel" '*.so' -d linkage
# A library from Homebrew exists only on the computer that built the wheel.
if otool -L linkage/*.so | tail -n +2 | grep -v -E '^\s+(/usr/lib|/System)/'
then
    echo "Stopping, the wheel links to the library above, which is not part" \
         "of macOS. Disable the library in the configure command" >&2
    exit 1
fi
cp "$wheel" "$output/"
