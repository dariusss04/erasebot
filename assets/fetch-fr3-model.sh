#!/usr/bin/env bash
# The FR3 model for the MuJoCo simulation (Apache-2.0, google-deepmind/mujoco_menagerie), pinned. Not needed on the real robot.
set -e
cd "$(dirname "$0")"
[ -d menagerie/franka_fr3 ] && { echo "already there"; exit 0; }
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git menagerie
git -C menagerie sparse-checkout set franka_fr3
git -C menagerie checkout -q 370c43965323c0944b433b202aac5058b5f907a9
