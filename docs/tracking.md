# How tracks are matched

The detector returns person boxes, not identities. Each new track gets an integer ID that is meaningful only inside one video.

1. On detector frames, predict the positions of recently seen tracks using their last measured velocity. Use Hungarian assignment to match overlapping boxes (IoU of at least 0.4).
2. For remaining boxes, compare full-body HSV histograms, jersey colour, a local binary pattern over the torso, and proximity to the last exit edge. A second assignment pass accepts scores of at least 0.65. The weights live in `player_reid/config.py`.
3. Confirm a track after three observations. Between detector frames, extrapolate its box without counting a new observation. If the next detection misses the player, hide the box but retain the ID for up to 30 source frames since its last observation.

This is a short-term appearance heuristic, not identification of named players. Similar kits, occlusion, camera cuts and long absences may cause ID switches. No ground-truth identity labels are supplied, so the track counts are not accuracy measurements.
