#!/bin/bash
# Download the 25 core lectures and their English subtitles, sample frames at 1 fps.
# Run from the release root with LVMR_ROOT pointing at a work folder that holds data/queries_clean.json.
set -u
R=${LVMR_ROOT:-$(pwd)}; cd "$R"
mkdir -p data/videos data/subs data/frames
python - <<'PY' > data/ids.txt
import json
for v in sorted({(r['video_id'], r['yt']) for r in json.load(open('data/queries_clean.json'))}): print(v[0], v[1])
PY
while read vid yt; do
  [ -f data/frames/$vid/.done ] && continue
  yt-dlp -q --no-warnings -f "bv*[height<=360][ext=mp4]/bv*[height<=360]/worst" \
     --write-auto-subs --write-subs --sub-langs "en.*,en" --sub-format vtt \
     -o "data/videos/${vid}.%(ext)s" "https://www.youtube.com/watch?v=$yt" </dev/null || { echo "download failed: $vid"; continue; }
  # the first English track in glob order is the transcript (as in the paper)
  for s in data/videos/${vid}.en*.vtt; do [ -f "$s" ] && mv -f "$s" data/subs/${vid}.vtt && break; done
  mkdir -p data/frames/$vid
  f=$(ls data/videos/${vid}.* | grep -v vtt | head -1)
  ffmpeg -nostdin -loglevel error -y -i "$f" -vf fps=1,scale=448:-1 -q:v 4 data/frames/$vid/%05d.jpg && touch data/frames/$vid/.done
done < data/ids.txt
