# Matched paper follow-up

These results evaluate the archived paper/legacy implementation, not the redesigned architecture described in the repository root README. Three seed-0 trainings share initialization, demonstration order and a 10,000-step budget. The newly frozen 32-scene plan is distinct from the historical pilot manifest. Six checkpoint evaluations and 192 saved-action replays passed local audits.

At 10,000 steps: dense 26/32, sparse-global 10/32, DFA 11/32. These observations do not establish a robustness or full-policy speed advantage. Small-subset diagnostics are teacher-forced prediction checks, not autonomous task success.

The full original training archive (2,482,486,977 bytes) was locally SHA256 verified: 353b6084d3ef54af9160c794cc8909537fd48e858405f8432a04d441e2bf2f41. Its inventory contains 2,712 files including all three final models, intermediate checkpoints, evaluation records and source. The separate diagnostic archive was also verified. Model archives are not stored as ordinary Git blobs.

The portable delivery ZIP is 2,642,446,987 bytes, SHA256 9b0b2b87733421858cb65368c0f83e225c5bea9d9855201857df5e75887495d7. Runpod GPU pod was stopped and returned EXITED on 2026-11-12; retained storage may still incur charges. Manuscript/rebuttal remain working drafts, not submitted.
