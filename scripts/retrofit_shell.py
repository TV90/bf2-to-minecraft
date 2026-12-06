"""Stage a sealed terrain shell for an existing Java 1.20.1 overworld."""
import argparse
from collections import defaultdict
from hashlib import file_digest, sha256
import io
import json
import os
from pathlib import Path
import re
import shutil
from struct import pack_into
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import zlib

try:
    import nbtlib as n
except ModuleNotFoundError as error:
    vendor = Path(__file__).resolve().parent / "vendor"
    if error.name != "nbtlib" or not vendor.is_dir():
        raise
    sys.path.insert(0, str(vendor))
    import nbtlib as n
import numpy as np

from anvil import terrain_shell
from update_world import closed_world, decode, encode, item
from verify import get_values


MIN_Y = -64
Y = np.arange(16, dtype="i2")[:, None]
ALLOWED_FILL = {"stone", "deepslate", "granite", "diorite", "andesite", "tuff", "dirt"}
REGION_FILE = re.compile(r"r\.-?\d+\.-?\d+\.mca")


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def load_plan(path):
    with np.load(path, allow_pickle=False) as plan:
        start = int(plan["start"].item())
        surface = plan["height"]
        protected = plan["buried"]
    width = len(surface)
    if (surface.shape != (width, width) or not width or width % 16 or start % 16
            or surface.dtype.kind not in "iu" or surface.min() < -57 or surface.max() > 319
            or start < -32768 or start + width > 32768):
        raise ValueError("Use a square, chunk-aligned height grid within the supported coordinates and heights")
    if protected.ndim != 2 or protected.shape[1] != 4 or protected.dtype.kind not in "iu":
        raise ValueError("buried must be an integer array of [x, y, z, group] rows")
    x, y, z, group = protected.T
    if (np.any(x < start) or np.any(x >= start + width) or np.any(z < start)
            or np.any(z >= start + width) or np.any(y < MIN_Y) or np.any(y > 319)):
        raise ValueError("Protected coordinates must lie inside the patch")
    surface = surface.astype("i2")
    order = np.argsort(group)
    ordered = protected[order]
    groups = np.split(ordered, np.flatnonzero(np.diff(group[order])) + 1)
    base, lower, lining = terrain_shell(start, surface, groups)
    protected_positions = {tuple(p) for p in protected[:, :3].tolist()}
    sides = defaultdict(set)
    for x, y, z, _ in lining.tolist():
        if (x, y, z) not in protected_positions:
            sides[x // 16, z // 16].add((y, z % 16 * 16 + x % 16))
    return start, base, lower, sides


def block_states(original, ids, palette, air, bedrock):
    values = ids.copy()
    entries = list(original["palette"])
    target_names = list(palette)
    for name, mask in (("air", air), ("bedrock", bedrock)):
        if not mask.any():
            continue
        if name not in target_names:
            entries.append(n.Compound({"Name": n.String("minecraft:" + name)}))
            target_names.append(name)
        values[mask] = target_names.index(name)

    used, inverse = np.unique(values, return_inverse=True)
    state = n.Compound({"palette": n.List[n.Compound]([entries[j] for j in used])})
    if len(used) > 1:
        bits = max(4, (len(used) - 1).bit_length())
        per = 64 // bits
        data = np.zeros(((4096 + per - 1) // per, per), dtype="u8")
        data.ravel()[:4096] = inverse
        packed = np.bitwise_or.reduce(data << (np.arange(per, dtype="u8") * bits), axis=1)
        state["data"] = n.LongArray(packed.view("i8").astype(">i8"))
    return state, [target_names[j] for j in used], inverse


def edit_chunk(record, cx, cz, base, lower, sides, fill):
    if len(record) < 5 or record[4] != 2:
        raise ValueError(f"Unsupported chunk compression at {cx}, {cz}")
    chunk = decode(record)
    if ((int(chunk["xPos"]), int(chunk["zPos"])) != (cx, cz)
            or int(chunk["DataVersion"]) not in (2860, 3465)
            or str(chunk["Status"]) not in ("full", "minecraft:full")):
        raise ValueError(f"Expected a complete, compatible chunk at {cx}, {cz}")
    base = base.ravel()
    lower = lower.ravel()
    highest_core_section = (int(base.max()) - 1) // 16
    side_sections = defaultdict(list)
    for y, pos in sides:
        side_sections[y // 16].append(y % 16 * 256 + pos)

    old_sections = {}
    for section in chunk["sections"]:
        sy = int(section["Y"])
        if sy < -4 or (sy > highest_core_section and sy not in side_sections):
            continue
        if "block_states" not in section:
            raise ValueError(f"Missing terrain section at {cx}, {cz}, section {sy}")
        y = Y + sy * 16
        air = (y < lower).ravel()
        bedrock = ((y < base) & (y >= lower)).ravel()
        bedrock[side_sections.get(sy, [])] = True

        previous = section["block_states"]
        palette, old_ids = get_values(previous)
        if old_ids is None:
            old_ids = np.zeros(4096, dtype="u2")
        allowed = np.array([material.partition("[")[0] in fill for material in palette])[old_ids]
        if sy == -4:
            allowed[:256] |= np.array([material == "bedrock" for material in palette])[old_ids[:256]]
        unsafe = (air | bedrock) & ~allowed
        if unsafe.any():
            pos = int(np.flatnonzero(unsafe)[0])
            where = (cx * 16 + pos % 16, sy * 16 + pos // 256, cz * 16 + pos // 16 % 16)
            raise ValueError(f"Protected block {palette[old_ids[pos]]} at {where}. Review the height or buried volume.")
        new_state, new_names, new_ids = block_states(previous, old_ids, palette, air, bedrock)
        section["block_states"] = new_state
        old_sections[sy] = (previous, new_names, new_ids)

    required = set(range(-4, highest_core_section + 1)) | set(side_sections)
    if set(old_sections) != required:
        raise ValueError(f"Incomplete source terrain at {cx}, {cz}")
    packed = encode(chunk)
    readback = decode(packed)
    for section in readback["sections"]:
        sy = int(section["Y"])
        if sy not in old_sections:
            continue
        previous, names, ids = old_sections[sy]
        actual_names, actual_ids = get_values(section["block_states"])
        if actual_names != names or (len(names) > 1 and not np.array_equal(actual_ids, ids)):
            raise RuntimeError(f"Block state readback failed at {cx}, {cz}, section {sy}")
        section["block_states"] = previous
    restored = io.BytesIO()
    readback.write(restored)
    if restored.getvalue() != zlib.decompress(record[5:]):
        raise RuntimeError(f"Chunk metadata differs at {cx}, {cz}")
    return packed


def stage(world, plan, out, fill):
    start, base, lower, sides = load_plan(plan)
    first = start // 16
    end = first + len(base) // 16
    if not (world / "level.dat").is_file() or not (world / "region").is_dir():
        raise ValueError("Select a Minecraft Java save directory")
    if out.exists() or world in out.parents:
        raise ValueError("Use a fresh output directory outside the live world")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="shell-", dir=out.parent) as temp:
        ready = Path(temp) / "patch"
        ready.mkdir()
        files = {}
        for rz in range(first // 32, (end - 1) // 32 + 1):
            for rx in range(first // 32, (end - 1) // 32 + 1):
                name = f"r.{rx}.{rz}.mca"
                source = world / "region" / name
                original = source.read_bytes()
                output = bytearray(4096) + original[4096:8192]
                for index in range(1024):
                    cx, cz = rx * 32 + index % 32, rz * 32 + index // 32
                    record = item(original, index)
                    if first <= cx < end and first <= cz < end:
                        if not record:
                            raise ValueError(f"Source chunk missing at {cx}, {cz}")
                        x, z = (cx - first) * 16, (cz - first) * 16
                        area = np.s_[z:z + 16, x:x + 16]
                        record = edit_chunk(record, cx, cz, base[area], lower[area], sides[cx, cz], fill)
                    if record is None:
                        continue
                    count = (len(record) + 4095) // 4096
                    if count >= 256:
                        raise ValueError(f"Oversized chunk at {cx}, {cz}")
                    pack_into(">I", output, 4 * index, (len(output) // 4096) * 256 + count)
                    output.extend(record)
                    output.extend(bytes(count * 4096 - len(record)))
                    if item(output, index) != record:
                        raise RuntimeError(f"Region readback failed at {cx}, {cz}")
                (ready / name).write_bytes(output)
                files[name] = {"before": sha256(original).hexdigest(), "after": digest(ready / name)}
                print("Verified", name, flush=True)
        report = {"schema": 1, "chunks": (end - first) ** 2, "columns": int(base.size), "regions": files}
        (ready / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        ready.rename(out)


def install(world, patch):
    if not (world / "level.dat").is_file() or world == patch or world in patch.parents:
        raise ValueError("Use separate save and staged patch directories")
    report = json.loads((patch / "manifest.json").read_text("utf8"))
    region_dir = world / "region"
    if report["schema"] != 1 or region_dir.resolve() != region_dir:
        raise ValueError("Unexpected patch format or linked region directory")
    with closed_world(world):
        pending = []
        for name, hashes in sorted(report["regions"].items()):
            if not REGION_FILE.fullmatch(name):
                raise ValueError(f"Invalid region name: {name}")
            source, target = patch / name, region_dir / name
            if source.resolve() != source or target.resolve() != target or digest(source) != hashes["after"]:
                raise ValueError(f"Invalid staged file or linked path: {name}")
            live = digest(target)
            if live == hashes["after"]:
                continue
            if live != hashes["before"]:
                raise ValueError(f"Save changed since staging: {name}")
            pending.append((source, target, hashes["after"]))
        for source, target, expected in pending:
            with NamedTemporaryFile(dir=region_dir, prefix="shell-", suffix=".tmp", delete=False) as file:
                temporary = Path(file.name)
            try:
                shutil.copyfile(source, temporary)
                if digest(temporary) != expected:
                    raise ValueError(f"Temporary copy verification failed: {target.name}")
                os.replace(temporary, target)
                if digest(target) != expected:
                    raise RuntimeError(f"Installed hash differs: {target.name}")
            finally:
                temporary.unlink(missing_ok=True)
        print(f"Updated {len(pending)} regions. {len(report['regions'])} region hashes verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("stage", help="Write a verified patch to a new directory")
    prep.add_argument("--world", type=Path, required=True)
    prep.add_argument("--plan", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--fill", nargs="+", choices=sorted(ALLOWED_FILL), default=sorted(ALLOWED_FILL))
    apply = sub.add_parser("apply", help="Install the checked patch to the closed world")
    apply.add_argument("--world", type=Path, required=True)
    apply.add_argument("--patch", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "stage":
        stage(args.world.resolve(), args.plan.resolve(), args.out.resolve(), set(args.fill))
    else:
        install(args.world.resolve(), args.patch.resolve())


if __name__ == "__main__":
    main()
