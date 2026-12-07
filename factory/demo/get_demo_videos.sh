#!/usr/bin/env bash
# Downloads two sample videos from Intel's public sample-videos repository
# (CC BY 4.0, https://github.com/intel-iot-devkit/sample-videos).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p videos
for name in worker-zone-detection people-detection; do
  if [ ! -s "videos/$name.mp4" ]; then
    echo "Downloading $name.mp4"
    curl -fL --retry 3 -o "videos/$name.mp4" \
      "https://github.com/intel-iot-devkit/sample-videos/raw/master/$name.mp4"
  fi
done
echo "Done."
