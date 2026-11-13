"""Package only USD dependencies needed by the eight AnyTask scenes.

Run with an Isaac Lab interpreter. Preserves relative paths and
object metadata; fails if a referenced asset is absent or outside the source root.
"""

import argparse
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path


def package(source, destination):
    from pxr import Sdf, UsdUtils

    source = source.resolve()
    tasks = Path(__file__).resolve().parents[1] / "expertgen/data/anytask"
    roots = {
        "usd/franka/fr3_ft_robotiq_2f_85_finrays_tcp/usd/fr3_ft_robotiq_2f_85_finrays.usd",
        "usd/table/FM_Table_instanceable.usd",
    }
    for file in sorted(tasks.glob("*.json")):
        data = json.loads(file.read_text())
        roots.update(obj.get("asset_path", obj.get("path")) for obj in data["objects"])
    files = set()
    usd_layers = set()
    relocated = {}
    simulator_materials = {"OmniPBR.mdl", "OmniGlass.mdl"}
    for relative in sorted(roots):
        path = source / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(path)))
        unresolved = [name for name in unresolved if name not in simulator_materials]
        for name in unresolved:
            # Some original drawer textures use the author's absolute path.
            # Resolve only an existing matching path inside the asset tree.
            marker = "/usd/"
            replacement = source / ("usd/" + name.split(marker, 1)[1]) if marker in name else None
            if replacement is None or not replacement.is_file():
                raise FileNotFoundError(f"Unresolved USD dependency of {path}: {name}")
            relocated[name] = replacement
            files.add(replacement)
        files.add(path)
        usd_layers.update(Path(layer.realPath) for layer in layers)
        files.update(usd_layers)
        files.update(Path(asset) for asset in assets)
        metadata = path.with_suffix(".metadata.pkl")
        if metadata.is_file():
            files.add(metadata)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with tempfile.TemporaryDirectory() as staging, tarfile.open(temporary, "w:gz") as archive:
        for file in sorted(files):
            relative = file.resolve().relative_to(source)
            packaged = file
            if file in usd_layers:
                packaged = Path(staging) / relative
                packaged.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file, packaged)
                layer = Sdf.Layer.FindOrOpen(str(packaged))
                def rewrite(asset_path):
                    target = relocated.get(asset_path)
                    if target is None and Path(asset_path).is_absolute():
                        candidate = Path(asset_path)
                        if candidate.is_relative_to(source):
                            target = candidate
                    return os.path.relpath(target, file.parent) if target else asset_path
                UsdUtils.ModifyAssetPaths(layer, rewrite)
                layer.Save()
            archive.add(packaged, arcname=str(Path("anytask/assets") / relative), recursive=False)
    temporary.replace(destination)
    manifest = {"files": [str(p.relative_to(source)) for p in sorted(files)], "roots": sorted(roots),
                "simulator_materials": sorted(simulator_materials), "relocated_paths": len(relocated)}
    destination.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Packaged {len(files)} files into {destination} ({destination.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path, help="Original AnyTask assets directory")
    p.add_argument("--output", required=True, type=Path)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    launcher = AppLauncher(args)
    try:
        package(args.source, args.output)
    except Exception:
        import sys
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    launcher.app.close()
