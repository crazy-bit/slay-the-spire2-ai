"""Build against the installed .NET assemblies in place. Never write to Steam."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from engine.extract_localization import extract

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT/"engine"


def setup(game):
    game = game.resolve(strict=True)
    if game in ROOT.parents or game == ROOT:
        raise ValueError("Place SpirePilotLab outside the game installation")
    lib = game/"data_sts2_windows_x86_64"
    dll = lib/"sts2.dll"
    pck = game/"SlayTheSpire2.pck"
    release = json.loads((game/"release_info.json").read_text(encoding="utf-8-sig"))
    if release["version"]!="v0.111.1":
        print("Warning: compatibility tested only on v0.111.1")
    with dll.open("rb") as fh:
        digest = hashlib.file_digest(fh,"sha256").hexdigest()
    print("Game", release["version"], "commit", release["commit"], "sha256", digest, flush=True)
    env = dict(os.environ, DOTNET_NOLOGO="1", DOTNET_CLI_TELEMETRY_OPTOUT="1",
               DOTNET_CLI_HOME=str(ROOT/".dotnet-home"))
    subprocess.run(["dotnet","build",str(ENGINE/"src/Sts2Headless/Sts2Headless.csproj"),
                    "-c","Release",f"-p:StsBin={lib}","-p:NuGetAudit=false","-v:q"],
                   env=env,cwd=ROOT,check=True)
    n=extract(pck, ENGINE)
    config=dict(bin=str(lib),version=release["version"],commit=release["commit"],
                sha256=digest,localization_tables=n)
    (ROOT/"local.json").write_text(json.dumps(config, indent=2),encoding="utf-8")
    print(f"Ready. {n} localization tables. Run: python demo.py")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game",type=Path,
                        default=Path(r"G:\SteamLibrary\steamapps\common\Slay the Spire 2"))
    setup(parser.parse_args().game)
