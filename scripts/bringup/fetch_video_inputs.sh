#!/usr/bin/env bash
# Download the public video clips used as Video Studio bring-up inputs and cut them to the app's limits.
#
#   scripts/bringup/fetch_video_inputs.sh            # writes ~/bringup_inputs/video/
#
# The owner's OK (2026-12-15): real, openly licensed footage for the video checks (face swap, upscale),
# kept in ~/bringup_inputs/ only, never in the repo. Both clips are CC BY-SA 4.0 from Wikimedia Commons;
# the credits are written next to the clips in CREDITS.txt. Each source goes in its own folder (downloaded
# files are untrusted). Cuts (h264 + AAC mp4, inside config.py's limits):
#   rwic_interview/faceswap_5s5.mp4   one man facing the camera, 640x368, 30 fps, 5.5 s (face swap: <= 6 s, 180 frames)
#   rwic_interview/faceswap_2s.mp4    the same, 2 s, 60 frames (a face swap that has to run to its end, DV-295)
#   rwic_interview/upscale_3s8.mp4    the same, 24 fps, 3.8 s, 91 frames (upscale: <= 4 s, 96 frames, edge <= 960)
#   wp25_mireia/faceswap_cuts_5s5.mp4 a hard case: a woman's face between cuts to graphics, 540x960, 24 fps, 5.5 s
set -euo pipefail
B=${OUT_DIR:-$HOME/bringup_inputs/video}
UA="bringup-input-fetch/1.0 (generic client)"
mkdir -p "$B/rwic_interview/src" "$B/wp25_mireia/src"

get() {  # url dest
  [ -s "$2" ] || { curl -sSfL -A "$UA" -o "$2" "$1"; sleep 2; }
}
get https://upload.wikimedia.org/wikipedia/commons/0/0b/Rwicinterview3.webm "$B/rwic_interview/src/Rwicinterview3.webm"
get https://upload.wikimedia.org/wikipedia/commons/c/c3/WP25Mireia.webm "$B/wp25_mireia/src/WP25Mireia.webm"

enc=(-c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -c:a aac -b:a 128k -movflags +faststart)
ffmpeg -v error -y -ss 10 -t 5.5 -i "$B/rwic_interview/src/Rwicinterview3.webm" "${enc[@]}" "$B/rwic_interview/faceswap_5s5.mp4"
ffmpeg -v error -y -ss 10 -t 2 -i "$B/rwic_interview/src/Rwicinterview3.webm" "${enc[@]}" "$B/rwic_interview/faceswap_2s.mp4"
ffmpeg -v error -y -ss 30 -t 3.8 -i "$B/rwic_interview/src/Rwicinterview3.webm" -r 24 "${enc[@]}" "$B/rwic_interview/upscale_3s8.mp4"
ffmpeg -v error -y -ss 21.5 -t 5.5 -i "$B/wp25_mireia/src/WP25Mireia.webm" -vf scale=540:960 -r 24 "${enc[@]}" "$B/wp25_mireia/faceswap_cuts_5s5.mp4"

cat > "$B/CREDITS.txt" <<'EOF'
Bring-up inputs only (personal testing, not redistributed). Both clips from Wikimedia Commons, CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/). Cuts here are trimmed and re-encoded.

rwic_interview/  "Rwicinterview3.webm" by Onyinyeonuoha, CC BY-SA 4.0
                 https://commons.wikimedia.org/wiki/File:Rwicinterview3.webm
wp25_mireia/     "WP25Mireia.webm" by the Wikimedia Foundation (full credits on the file page), CC BY-SA 4.0
                 https://commons.wikimedia.org/wiki/File:WP25Mireia.webm
EOF

for f in "$B"/*/*.mp4; do
  printf '%s  ' "${f#$B/}"
  ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=width,height,r_frame_rate,nb_read_frames:format=duration -of csv=p=0 "$f" | paste -sd' '
done
