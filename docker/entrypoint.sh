#!/bin/sh
# Fetch a SoundFont at start-up if one is asked for and not there yet.
#   RECORDTIME_SOUNDFONT      where the renderer looks for it
#   RECORDTIME_SOUNDFONT_URL  where to download it from (e.g. a presigned bucket URL)
set -eu
if [ -n "${RECORDTIME_SOUNDFONT_URL:-}" ] && [ -n "${RECORDTIME_SOUNDFONT:-}" ] \
   && [ ! -f "$RECORDTIME_SOUNDFONT" ]; then
  mkdir -p "$(dirname "$RECORDTIME_SOUNDFONT")"
  curl -fsSL "$RECORDTIME_SOUNDFONT_URL" -o "$RECORDTIME_SOUNDFONT.part"
  mv "$RECORDTIME_SOUNDFONT.part" "$RECORDTIME_SOUNDFONT"
fi
exec "$@"
