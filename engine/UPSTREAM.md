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
