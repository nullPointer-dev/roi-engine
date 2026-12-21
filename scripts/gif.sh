#!/usr/bin/env sh
# make gif VIDEO=recording.mp4 START=01:12 SECONDS=12 [OUT=docs/demo.gif]
#
# Cuts the README's GIF from the demo recording with ffmpeg: at most 15 seconds, 12
# frames a second, a palette made for the clip, and the width stepped down (1200, 1000,
# 800, 640 px) until the file is under 5 MB.
set -eu
VIDEO="${VIDEO:?give VIDEO=path/to/recording}"
START="${START:-0}"
SECONDS_="${SECONDS:-12}"
OUT="${OUT:-docs/demo.gif}"
MAX=$((5 * 1024 * 1024))
command -v ffmpeg >/dev/null || { echo "ffmpeg is not installed" >&2; exit 1; }
[ -f "$VIDEO" ] || { echo "no such video: $VIDEO" >&2; exit 1; }
if [ "$(echo "$SECONDS_ > 15" | bc)" = 1 ]; then
  echo "SECONDS=$SECONDS_ is over the 15-second limit" >&2
  exit 1
fi
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$(dirname "$OUT")"
for width in 1200 1000 800 640; do
  f="fps=12,scale=${width}:-1:flags=lanczos"
  ffmpeg -loglevel error -y -ss "$START" -t "$SECONDS_" -i "$VIDEO" \
    -vf "$f,palettegen=stats_mode=diff" "$TMP/palette.png"
  ffmpeg -loglevel error -y -ss "$START" -t "$SECONDS_" -i "$VIDEO" -i "$TMP/palette.png" \
    -lavfi "$f [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" "$TMP/out.gif"
  size=$(wc -c < "$TMP/out.gif")
  if [ "$size" -le "$MAX" ]; then
    mv "$TMP/out.gif" "$OUT"
    echo "wrote $OUT: ${width} px wide, ${SECONDS_} s, $((size / 1024)) KB"
    exit 0
  fi
  echo "${width} px is $((size / 1024)) KB, over 5 MB; trying narrower"
done
echo "still over 5 MB at 640 px: try a shorter SECONDS" >&2
exit 1
