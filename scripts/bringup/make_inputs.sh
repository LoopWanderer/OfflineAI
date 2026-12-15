#!/usr/bin/env bash
# Make the Virtual Staging bring-up photos with the app's own FLUX Generate (real ComfyUI).
#
#   scripts/bringup/make_inputs.sh [name ...]        # no names: every picture below (existing ones are skipped)
#
# Machine 2's `~/bringup_inputs/` was lost with the machine (2026-12-15), and the prompts behind it were never
# recorded, so machine 3 made a new set from this script. Its prompts and seeds are the record: the same
# script on the same models gives the same pictures, so the set can be made again on any machine.
# The pictures go to $DEST (default ~/bringup_inputs/staging/inputs), outside the repo, and each
# run's wall time and peaks go to ~/bringup_inputs/runs/ (scripts/bringup/measure.sh).
# People (synthetic only, the owner's rule) go to $PEOPLE_DEST (default ~/bringup_inputs/people), also
# outside the repo. So far the face-swap source face and the photo it is swapped onto (2026-12-15); the
# try-on set (people, garments, painted masks) is still to make (BRINGUP_LOG 2026-12-15).
set -eu
cd "$(dirname "$0")/../.."
DEST=${DEST:-$HOME/bringup_inputs/staging/inputs}
PEOPLE_DEST=${PEOPLE_DEST:-$HOME/bringup_inputs/people}
SEED=${SEED:-20261210}
mkdir -p "$DEST" "$PEOPLE_DEST"

# name | size | prompt
PHOTOS=$(cat <<'EOF'
empty_room|1024x768|real estate photo of an empty living room, bare light oak floor, white walls, a large window with daylight on the left, a radiator under the window, no furniture, no people, wide angle, eye level, photorealistic
empty_bedroom|1024x768|real estate photo of an empty bedroom, light grey carpet, pale beige walls, one window with soft daylight, no furniture, no people, wide angle, eye level, photorealistic
empty_kitchen_diner|1024x768|real estate photo of a bare empty open-plan room, a white fitted kitchen with flush cabinets along the far wall only, a wide open expanse of bare polished concrete floor in the foreground, white walls, minimal, wide angle, eye level, photorealistic
furnished_living|1024x768|real estate photo of a dated furnished living room, brown leather sofa, wooden coffee table, patterned rug, floral curtains, beige walls, no people, wide angle, photorealistic
furnished_bedroom|1024x768|real estate photo of a dated furnished bedroom, pine double bed with a quilted cover, pine wardrobe, cream walls, no people, wide angle, photorealistic
house_front|1024x768|real estate photo of a two-storey suburban brick house from the street, plain patchy lawn, grey sky, no people, no cars, photorealistic
house_bungalow|1024x768|real estate photo of a white single-storey bungalow from the front yard, bare dirt garden, overcast sky, no people, no cars, photorealistic
armchair|1024x1024|product photo of a mustard yellow upholstered armchair with four wooden legs, three-quarter view, plain white studio background, soft shadow, photorealistic
sofa|1024x1024|product photo of a three-seat dark green velvet sofa with brass legs, front view, plain white studio background, soft shadow, photorealistic
artdeco_reference|1024x768|interior design photo of an art deco living room, emerald velvet sofa, black and gold geometric patterns, brass lamps, marble side table, curved forms, photorealistic
EOF
)

# Synthetic people (into $PEOPLE_DEST). faceswap_source: the face to swap FROM in the face-swap checks
# (Image Studio and Video Studio; DV-293, DV-294, DV-295). faceswap_target: a still photo to swap it ONTO
# (Image Studio's face swap; verify_phase2.py --face-target, KI-148).
PEOPLE=$(cat <<'EOF'
faceswap_source|1024x1024|studio headshot photo of a man in his fifties with short grey hair and a full grey beard, front-facing, looking straight at the camera, head and shoulders, neutral expression, soft even lighting, plain light grey background, sharp focus, photorealistic
faceswap_target|1024x1024|photo of a woman in her thirties with shoulder-length dark brown hair, front-facing, looking at the camera, head and shoulders, slight smile, wearing a navy blue sweater, standing in a sunlit park with soft green background bokeh, natural daylight, sharp focus, photorealistic
EOF
)

want=" $* "
all=$(( $# == 0 ))
make_set() {  # <dest folder> <name|size|prompt lines>
  local dest=$1 list=$2 name size prompt tmp out
  while IFS='|' read -r name size prompt; do
    [ -z "$name" ] && continue
    if [ "$all" -eq 0 ] && [[ "$want" != *" $name "* ]]; then continue; fi
    if [ -f "$dest/$name.png" ]; then echo "skip $name (exists)"; continue; fi
    tmp=$(mktemp -d)
    OFFLINE_AI_COMPONENT_MODES=comfy=real scripts/bringup/measure.sh "input_$name" \
      env/bin/python scripts/test_generate.py t2i --seed "$SEED" --size "$size" --prompt "$prompt" --out "$tmp"
    shopt -s nullglob; out=("$tmp"/*.png); shopt -u nullglob
    [ ${#out[@]} -eq 1 ] || { echo "make_inputs: expected one picture for $name, got ${#out[@]}" >&2; exit 1; }
    mv "${out[0]}" "$dest/$name.png"; rmdir "$tmp"
    echo "made $dest/$name.png"
  done <<< "$list"
}
make_set "$DEST" "$PHOTOS"
make_set "$PEOPLE_DEST" "$PEOPLE"
