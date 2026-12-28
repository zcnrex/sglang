"""Capture each tile with its own DeepGEMM launch attributes and tensor maps."""

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache
from hashlib import sha256
from pathlib import Path

import deep_gemm
import torch
import torch.distributed as dist
from binary import emit, field, pack, read
from graph_heads import listing
from joint_policy import HINTS
from mega_config import build, shape
from mega_registers import edits, recolor, verify
from plan_mega import IMAGES, groups, rewrite

TILES = "16:8,32:8,64:16,96:16,128:32,192:24,240:24"
PROFILES = {"s", "x", "xs", "r", "b", "p", "xp"}
HINT_PROFILES = {"a", "af", "al", "f", "l"}
# Keys encode the tile override, if any, followed by template changes.
COMBINATIONS = {
    8: ("f", "fx", "fs", "fr", "fb"),
    256: ("96:24:af", "96:24:f", "96:16:af", "96:16:f"),
    896: ("240:24:p", "240:24:pb", "240:24:pf", "240:24:pbf"),
    1024: ("240:24:b", "240:24:p", "240:24:a", "240:24:x"),
    4096: ("pf", "paf", "pb", "pbf"),
}
ACTIVATIONS = {
    8: ("fd", "fzd", "afzd", "fqd"),
    256: ("96:16:fd", "96:24:fd", "96:16:fzd", "96:24:fzd", "96:24:fqd"),
    768: ("192:32:bd", "192:32:ad", "192:24:ad", "192:16:ad", "bad", "aqd"),
}
# Apply the post-pass to the very same compiler image on both paths.
POST = {
    8: (("afzd", "fzd"), ("issue", "pack", "base", "role")),
    256: (("96:16:fzd", "96:24:fzd"), ("issue", "pack", "base", "mid")),
    768: (
        ("192:32:ad", "192:16:ad", "192:24:ad", "bad"),
        ("alu", "role", "color", "broad", "near"),
    ),
    1024: (("240:24:p",), ("issue", "pack", "base", "far")),
}
TRANSFER = {
    8: (("afzd",), ("base_2", "role_4", "pack_6", "near_2", "alu_6")),
    256: (("96:24:fzd",), ("mid_4", "issue_4", "pack_4", "near_4", "role_4")),
    896: (("240:24:p",), ("issue", "base", "pack", "far")),
}
COMPOSED = {
    tag.split(":")[-1]
    for menu in (COMBINATIONS, ACTIVATIONS)
    for tags in menu.values()
    for tag in tags
}
APPROVED = IMAGES | set(
    Path(__file__).with_name("mega_images.txt").read_text().splitlines()
)


@contextmanager
def tile(m, store):
    key = "DG_MEGA_MOE_TILES"
    if os.getenv(key):
        raise ValueError("The joint experiment requires default tile selection")
    os.environ[key] = f"2,{m},{store},128,2"
    try:
        yield
    finally:
        os.environ.pop(key)


def fingerprint(path):
    return sha256(
        path.read_bytes() + path.with_suffix(".sass").read_bytes()
    ).hexdigest()


def record(path):
    path.with_suffix(".stamp").write_text(fingerprint(path))


def cached(path):
    stamp = path.with_suffix(".stamp")
    return stamp.exists() and stamp.read_text() == fingerprint(path)


@cache
def compile_one(src, config, schedule=None):
    if config not in PROFILES | HINT_PROFILES | COMPOSED:
        raise ValueError("Unknown template")
    folder = Path("variants") / src.parent.name / config
    if schedule is not None:
        folder = folder / ("net" if schedule else "list")
    if cached(folder / "kernel.cubin"):
        return folder / "kernel.cubin"
    include = Path(deep_gemm.__file__).parent / "include"
    path = build(src, include, folder, config, schedule)
    read(path)
    record(path)
    return path


def profiles(src, configs):
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = pool.map(lambda name: compile_one(src, name), configs)
        return dict(zip(configs, paths))


def capture_tile(step, capture, m, store):
    with tile(m, store):
        step()
        torch.cuda.synchronize()
        variant, source = capture()
    if shape(source)[:3] != (m, store, store):
        raise ValueError("Unexpected tile")
    return variant, source


def joint_runs(graphs, step, capture, count):
    c, src = capture()
    runs = {
        "ptxas": graphs.make_replay(c, None),
        "reload": graphs.make_replay(c, os.fsencode(src)),
    }
    study = os.getenv("JOINT", "tiles")
    if not dist.get_rank():
        print(count, "default", shape(src), src)
        if not src.with_suffix(".sass").exists():
            read(src)
    if study in (
        "calibrate",
        "validate",
        "refine",
        "compose",
        "balance",
        "post",
        "transfer",
    ):
        return candidates(graphs, step, capture, c, src, count, runs, study)
    if study in ("profiles", "cache"):
        m, l1, l2, _ = shape(src)
        configs = ["s", "x", "xs", "r", "b"]
        if m > 2 * l1:
            configs += ["p", "xp"]
        if study == "cache":
            configs = ["f", "l", "a", "af", "al"]
        paths = [profiles(src, configs) if not dist.get_rank() else None]
        dist.broadcast_object_list(paths)
        for name, path in paths[0].items():
            runs[name] = graphs.make_replay(c, os.fsencode(path))
        return runs
    if study != "tiles":
        raise ValueError("Unknown joint study")
    for pair in os.getenv("TILES", TILES).split(","):
        m, store = map(int, pair.split(":"))
        variant, source = capture_tile(step, capture, m, store)
        if not dist.get_rank():
            print("captured", source)
            if not source.with_suffix(".sass").exists():
                read(source)
        runs[f"tile-{m}-{store}"] = graphs.make_replay(variant, None)
    return runs


@cache
def schedule_image(src, model, policy):
    hint_name, sep, bits = policy.partition("_")
    mask = int(bits) if sep else 3
    if mask not in range(1, 8):
        raise ValueError("Invalid transfer priority")
    policy = hint_name
    if policy not in (*HINTS, "color", "broad", "issue", "pack"):
        raise ValueError("Unknown schedule")
    ops, words = listing(src.with_suffix(".sass"))
    digest = sha256(pack(words)).hexdigest()
    if digest not in APPROVED:
        raise ValueError(f"Unexpected instruction image {digest}")
    # A separate cache hint on packed weights gives the two adjacent
    # transfers distinct descriptor registers. Skip nonadjacent pairs.
    windows = list(groups(ops, words, separate_hints=True))
    if len(windows) not in (6, 7, 9) or sum(k == "tma" for i, k in windows) not in (
        4,
        7,
    ):
        raise ValueError("Unexpected copy groups")
    folder = Path("variants") / digest
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{'net' if model else 'list'}-{policy}_{mask}.cubin"
    if cached(out):
        return out
    hint = {"color": "role", "broad": "role", "issue": "base", "pack": "base"}.get(
        policy, policy
    )
    new = rewrite(ops, words, windows, model, hint, True, mask)
    if policy in ("broad", "issue", "pack"):
        for i, op in enumerate(ops):
            if (new[i] >> 122) & 15 or (new[i] >> 105) & 15 not in range(1, 12):
                continue
            if policy == "broad" and op.startswith(
                ("F2", "FSET", "FMNMX", "PRMT", "SHF", "LOP3")
            ):
                new[i] = field(new[i], 109, 1, 0)
            if policy in ("issue", "pack") and op.startswith(
                ("U", "IADD", "IMAD", "LEA")
            ):
                new[i] = field(new[i], 109, 1, 1)
            if policy == "pack" and op.startswith(("F2", "PRMT", "SHF", "LOP3")):
                new[i] = field(new[i], 109, 1, 0)
    if policy == "color":
        before = new
        new = recolor(ops, before, model)
    emit(src, out, words, new)
    if policy == "color":
        verify(ops, before, new, out)
    record(out)
    return out


def candidates(graphs, step, capture, c, src, count, runs, study):
    selected = json.loads(Path(os.environ["JOINT_PLAN"]).read_text())[str(count)]
    wanted = defaultdict(list)
    if study == "refine":
        # Reconsider both finalists with both schedulers. Critical-path
        # ties in the conventional scheduler always use original position.
        for side in ("list", "net"):
            config, hint = selected[side].split("-", 1)[1].rsplit("-", 1)
            wanted[config].append(hint)
    elif study in ("validate", "compose", "balance", "post", "transfer"):
        for key in ("tuned", "list", "net"):
            name, rest = selected[key].split("-", 1)
            config, hint = rest.rsplit("-", 1)
            if name != ("net" if key == "net" else "list"):
                raise ValueError("Wrong scheduler in validation plan")
            if key == "tuned" and (config != "stock" or hint not in HINTS):
                raise ValueError("Expected the original tuned list baseline")
            wanted[config].append((key, name == "net", hint))
    else:
        for config in selected:
            wanted[config] = []
    if study in ("compose", "balance") or (study == "transfer" and count == 896):
        menu = ACTIVATIONS if study == "balance" else COMBINATIONS
        for tag in menu[count]:
            for side in ("list", "net"):
                wanted[tag].append((f"{side}-{tag}-source", side == "net", "source"))
    if study in ("post", "transfer"):
        tags, hints = (TRANSFER if study == "transfer" else POST)[count]
        for tag in tags:
            for hint in hints:
                for side in ("list", "net"):
                    key = f"{side}-{tag}-post{hint}"
                    wanted[tag].append((key, side == "net", "post" + hint))
    captures = {}
    compiled = {}
    if study not in ("calibrate", "refine"):
        with ThreadPoolExecutor(max_workers=4) as pool:
            for config, requests in wanted.items():
                for _, model, hint in requests:
                    if hint != "source" and not hint.startswith("post"):
                        continue
                    if config not in COMBINATIONS.get(count, ()) + ACTIVATIONS.get(
                        count, ()
                    ):
                        raise ValueError("Unexpected template combination")
                    *pair, tag = config.split(":")
                    pair = tuple(pair)
                    if pair and pair not in captures:
                        captures[pair] = capture_tile(step, capture, *map(int, pair))
                    slot = (config, model if hint == "source" else False)
                    if not dist.get_rank() and slot not in compiled:
                        _, source = captures.get(pair, (c, src))
                        compiled[slot] = pool.submit(compile_one, source, tag, slot[1])
    for config in wanted:
        variant, source = captures.get(tuple(config.split(":")[:-1]), (c, src))
        if config.startswith("tile-"):
            _, m, store = config.split("-")
            variant, source = capture_tile(step, capture, int(m), int(store))
        paths = [None]
        if not dist.get_rank():
            scheduled = study in ("calibrate", "refine") or any(
                h != "source" and not h.startswith("post") for _, _, h in wanted[config]
            )
            if scheduled and config != "stock" and not config.startswith("tile-"):
                source = compile_one(src, config)
            if not source.with_suffix(".sass").exists():
                read(source)
            if study == "refine":
                ops, words = listing(source.with_suffix(".sass"))
                tc = any(kind != "tma" for _, kind in groups(ops, words, True))
                schedules = []
                for hint in sorted(set(wanted[config])):
                    schedules.append((f"list-{config}-{hint}", False, hint))
                    for mask in range(1, 8) if tc else (1, 4, 5):
                        schedules.append(
                            (f"net-{config}-{hint}_{mask}", True, f"{hint}_{mask}")
                        )
                wanted[config] = schedules
            if study == "calibrate":
                hints = [*HINTS, "issue", "pack", "broad"]
                ops, words = listing(source.with_suffix(".sass"))
                if list(edits(ops, words, False)):
                    hints.append("color")
                wanted[config] = [
                    (f"{name}-{config}-{hint}", name == "net", hint)
                    for hint in hints
                    for name in ("list", "net")
                ]
            paths[0] = {}
            for key, model, hint in wanted[config]:
                if hint == "source":
                    path = compiled[config, model].result()
                elif hint.startswith("post"):
                    path = schedule_image(
                        compiled[config, False].result(), model, hint[4:]
                    )
                else:
                    path = schedule_image(source, model, hint)
                paths[0][key] = path
            print(count, config, len(paths[0]), "scheduled")
        dist.broadcast_object_list(paths)
        for key, path in paths[0].items():
            runs[key] = graphs.make_replay(variant, os.fsencode(path))
    return runs
