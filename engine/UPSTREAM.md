The C# headless runner, Godot stubs and extract_localization.py are adapted
from https://github.com/wuhao21/sts2-cli/tree/fec723a21741a1a33a4f54dc9b28c50df31d6e45
under the MIT license. See LICENSE in this directory.

SpirePilotLab changes for Windows v0.111.1 include read-only assembly references
through StsBin, no on-disk game DLL patching, JSON-only stdout, removal of
save/debug commands from the protocol, card target filtering and additional
observation fields. The upstream runtime Harmony adjustments for headless
animations, async waits, localization, and screen choices remain process-local.
Each episode starts a fresh .NET process. No game binaries, game text tables,
model weights or training examples are part of the source distribution.
V3 adds process-local suppression of missing sound, screen shake and delay calls in JungleMazeAdventure and DenseVegetation. Event rewards and follow-up fights are still handled by the installed game rules.

V6 adds export_map and resume_map over the private stdin pipe. The host never
accepts a save path. Only the training process persists these maps in its run.
The Node stub now returns sibling indices. Amalgamator audio and screen shake
are muted. A fixed visible-cell click order drives Crystal Sphere via the
installed game's CellClicked method, independently of the policy.
Trial portrait operations and the two Kaiser Crab arm BeforeDeath animation
and audio hooks are skipped in the host for v0.111.1. The GodotObject stub
exposes Connect and CallDeferred so the game's test-mode path can run.
