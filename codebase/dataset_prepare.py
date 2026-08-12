from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path

from image_metadata import (cluster_locations, resolve_telemetry, split_leakage,
                            write_metadata)

# 70:15:15. The larger validation and test shares are deliberate: the paper reports
# per-season, per-class AP, which at 80:10:10 would rest on roughly twenty instances a
# cell. They also match the ratio the manuscript has always stated.
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

# Default source when --source is not passed. "local" uses labels already in
# codebase/data/.draft/labels; "roboflow" downloads the export and rebuilds them.
SOURCE = "roboflow"  # "local" or "roboflow"

# Roboflow export coordinates. Everything comes from .env so no secrets live in
# this file. ROBOFLOW_PROJECT falls back to "roadsight"; API key and workspace
# must be set in .env for --source roboflow. ROBOFLOW_VERSION is managed by this
# script: it is generated on demand and written back to .env.
ROBOFLOW_PROJECT_DEFAULT = "roadsight"
# Roboflow export format identifier. "yolo26" is the current YOLO layout
# (train/valid/test with images/ + labels/ and a data.yaml) and matches the
# model family trained in train.py / tune.py. The on-disk layout is the same as
# the older "yolov8" export, so only the class list and label content differ.
ROBOFLOW_FORMAT = "yolo26"
# A "raw" version: one output per source image, pixels untouched. Augmentation is
# done at train time (see train.py), and baking it in here would both break the
# stem -> images/ pairing and leak variants of one photo across splits. Empty
# preprocessing also means no auto-orient, which matters because the labels are
# paired back to the untouched originals in images/.
RAW_VERSION_SETTINGS = {"augmentation": {}, "preprocessing": {}}
# Slack when comparing a version's created time against project.updated: the two
# are written by the same generate_version transaction and can land a few
# milliseconds apart in either order. Without it every run would see its own
# freshly generated version as already stale and regenerate forever.
STALE_TOLERANCE_S = 5.0

# This file lives in codebase/, so ROOT_DIR *is* codebase/ — the dataset and the
# .draft scratch area sit next to it. The raw capture tree does not: images/ is a
# sibling of codebase/ at the repo root (it was codebase/archive/ before being
# renamed and moved up), so SOURCE_IMAGES_DIR below reaches through ROOT_DIR.parent.
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
# Scratch area (gitignored): source labels, the temp export, leftover labels.
DRAFT_DIR = ROOT_DIR / ".draft"
SOURCE_LABELS_DIR = DRAFT_DIR / "labels"
# Temp raw Roboflow export (yolov8 layout) for --source roboflow. Its images are
# dropped as soon as it is extracted and the whole directory is deleted after the
# split — only the labels are used, paired against images/ originals.
ROBOFLOW_DOWNLOAD_DIR = DRAFT_DIR / "_roboflow"
# Unmatched (leftover) Roboflow labels — those with no images/ image — are kept
# here after the split.
LEFTOVER_LABELS_DIR = DRAFT_DIR / "leftover"
ENV_PATH = ROOT_DIR / ".env"
# The flat master image pool, keyed by the numeric stem that pairs each image
# with its label. Scanned non-recursively: the rest of images/ is a working
# area (raw DJI_*.JPG originals, skip/ piles, and dataset_ingest.py's per-batch
# <batch>/sorted/ staging folders whose renamed copies are also merged in here).
# Recursing would see every staged image twice and abort on a duplicate stem.
# Run dataset_ingest.py to add a new batch, then merge it into this directory.
SOURCE_IMAGES_DIR = ROOT_DIR.parent / "images" / "sorted"
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Roboflow image tags (summer/winter, bg, crosswalk, ...) live only in the
# project: a version export does NOT carry them, so once the export is stripped
# nothing on disk records which frames are summer and which are winter. They are
# therefore written beside data.yaml as part of the prepared dataset, and
# dataset_analysis.py reads them from there. Written by write_tags_json().
TAGS_PATH = DATA_DIR / "tags.json"
# The dataset manifest: one row per split image, joining the tags above with the
# DJI flight telemetry still embedded in the JPEGs (GPS, altitude, gimbal angles).
# Neither survives into a YOLO label file, which holds only `class cx cy w h`, so
# without this nothing on disk records where a frame was shot or how high. Written
# by image_metadata.write_metadata(), which owns the path and the schema. See that
# module for why the metadata sits in a sidecar instead of being written back into
# the images.
# The capture-season tags, and the single definition of them: dataset_analysis.py
# imports this rather than keeping its own copy, because a season the splitter
# stratifies on but the report does not recognise (or vice versa) fails silently --
# the images simply land in an "untagged" bucket and no error is raised. This is an
# explicit list, never derived from the tag vocabulary, since `bg`, `crosswalk` and
# `issue` are tags too.
SEASONS = ("summer", "winter", "autumn")
# The search API caps a page at 250 however large a limit is requested.
SEARCH_PAGE_LIMIT = 250
# search_all() pages by offset over an ordering the backend does not keep stable,
# so one pass returns the right number of ROWS but with duplicates — and thus
# silently misses images. Measured on this project (1147 images): three
# consecutive single-pass runs saw 1011, 974 and 940 unique ids, agreeing on only
# 747. Passes are repeated until the id set stops growing this many times in a
# row, which reaches the full set in 2-3 passes.
SEARCH_STABLE_PASSES = 3
# Guard against looping forever if the ordering never settles.
SEARCH_MAX_PASSES = 40


# --------------------------------------------------------------------------- #
# Roboflow / env helpers (previously imported from a `check_labels` module)
# --------------------------------------------------------------------------- #
def load_env(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file into a dict (quotes stripped)."""
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def roboflow_config() -> dict[str, str]:
    """Roboflow export coordinates, read from .env with sane fallbacks."""
    env = load_env(ENV_PATH)
    return {
        "api_key": env.get("ROBOFLOW_API_KEY", ""),
        "workspace": env.get("ROBOFLOW_WORKSPACE", ""),
        "project": env.get("ROBOFLOW_PROJECT", ROBOFLOW_PROJECT_DEFAULT),
        "version": env.get("ROBOFLOW_VERSION", ""),
        "format": ROBOFLOW_FORMAT,
    }


def open_project(cfg: dict[str, str]):
    """Return the Roboflow project handle described by cfg."""
    try:
        from roboflow import Roboflow
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise SystemExit("roboflow package not installed; run: pip install roboflow") from exc

    rf = Roboflow(api_key=cfg["api_key"])
    return rf.workspace(cfg["workspace"]).project(cfg["project"])


def set_env_value(path: Path, key: str, value: str) -> None:
    """Rewrite (or append) KEY=value in the .env file, leaving the rest alone."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for index, line in enumerate(lines):
        if line.strip().startswith(f"{key}="):
            lines[index] = f"{key}={value}"
            break
    else:
        lines.append(f"{key}={value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _stamp(epoch: float | None) -> str:
    """Format a Roboflow epoch timestamp for log messages."""
    from datetime import datetime

    if not epoch:
        return "unknown"
    return datetime.fromtimestamp(float(epoch)).strftime("%Y-%m-%d %H:%M:%S")


def find_version_info(project, version_number: str) -> dict | None:
    """Return the raw version dict for version_number, or None if absent."""
    if not version_number:
        return None
    for info in project.get_version_information():
        if Path(info["id"]).name == str(version_number):
            return info
    return None


def version_staleness(info: dict, project_images: int, project_updated: float) -> str | None:
    """Say why this version cannot be used as-is, or None if it is current."""
    if info.get("augmentation"):
        return "has augmentation enabled"
    if info.get("images") != project_images:
        return f"covers {info.get('images')} images, project now has {project_images}"
    if project_updated > float(info.get("created") or 0.0) + STALE_TOLERANCE_S:
        return (
            f"was generated {_stamp(info.get('created'))} but the project was modified "
            f"{_stamp(project_updated)} (annotations or classes changed since)"
        )
    return None


def generate_raw_version(project) -> str:
    """Generate a fresh raw version and pin it in .env; return its number."""
    new_version = str(project.generate_version(RAW_VERSION_SETTINGS))
    set_env_value(ENV_PATH, "ROBOFLOW_VERSION", new_version)
    print(f"generated version {new_version}; wrote ROBOFLOW_VERSION={new_version} to {ENV_PATH}")
    return new_version


def resolve_version(project, cfg: dict[str, str], allow_generate: bool, force: bool = False) -> str:
    """Return the version number to export, generating a raw one when stale.

    A Roboflow version is a frozen snapshot: it keeps the annotations AND the
    class list as they were the moment it was generated. Editing annotations,
    renaming/merging/deleting a class, or uploading images afterwards does not
    touch it, so a pinned version silently keeps exporting the old data.

    The pinned ROBOFLOW_VERSION is therefore reused only when all of these hold:
      * it exists and has no augmentation (see RAW_VERSION_SETTINGS);
      * it covers the same number of images the project now holds — raw versions
        apply no augmentation, so image count == source-image count;
      * it was generated at or after the project's last modification
        (project.updated).

    Generating a version bumps project.updated itself (to ~1 ms before the
    version's own created time), so a freshly generated version reads as
    current; STALE_TOLERANCE_S absorbs that ordering.

    KNOWN BLIND SPOT — this is what --force-generate exists for. Roboflow does
    NOT bump project.updated when an annotation is edited in place. Verified
    2026-07-27: fixing two out-of-range boxes left project.updated at exactly
    1785155362.542, unchanged. Such an edit moves none of the three signals —
    image count is identical, the class list is identical, and per-class
    annotation counts are identical too, so counting boxes would not help
    either. There is no metadata that reveals it; the only way to see moved
    coordinates is to generate a new snapshot and read it. So after editing
    annotations in the Roboflow UI, rerun with --force-generate.
    """
    pinned = cfg["version"]
    info = find_version_info(project, pinned)
    project_images = project.images
    project_updated = project.updated.timestamp() if project.updated else 0.0

    if force:
        if not allow_generate:
            raise SystemExit("--force-generate and --no-generate are mutually exclusive")
        print(f"--force-generate -> generating a raw version ({project_images} images)")
        return generate_raw_version(project)

    if info is None:
        reason = f"ROBOFLOW_VERSION={pinned!r} not found in project" if pinned else "no ROBOFLOW_VERSION set"
    else:
        stale = version_staleness(info, project_images, project_updated)
        if stale is None:
            print(f"using Roboflow version {pinned} ({project_images} images, no augmentation)")
            return pinned
        reason = f"version {pinned} {stale}"

    # The project may already hold a current raw version (generated here on an
    # earlier run, or from the Roboflow UI). Reuse the newest one rather than
    # piling up a near-identical version per run — and note this path is allowed
    # even under --no-generate, since nothing is created.
    for candidate in sorted(project.get_version_information(), key=lambda v: float(v.get("created") or 0.0), reverse=True):
        number = Path(candidate["id"]).name
        if number == str(pinned) or version_staleness(candidate, project_images, project_updated):
            continue
        set_env_value(ENV_PATH, "ROBOFLOW_VERSION", number)
        print(f"{reason} -> reusing current version {number}; wrote ROBOFLOW_VERSION={number} to {ENV_PATH}")
        return number

    if not allow_generate:
        raise SystemExit(f"{reason}; rerun without --no-generate to build a raw version")

    print(f"{reason} -> generating a raw version ({project_images} images)")
    return generate_raw_version(project)


def download_from_roboflow(dest: Path, project, version_number: str, cfg: dict[str, str]) -> Path:
    """Download the Roboflow export (yolov8 layout) into dest, return its path."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    version = project.version(int(version_number))
    # download() blocks on __wait_if_generating(), so a freshly generated
    # version does not need to be polled for here.
    dataset = version.download(cfg["format"], location=str(dest))
    return Path(dataset.location)


# Every image record in the project, fetched once per run (see fetch_project_images).
_PROJECT_IMAGES: list[dict] | None = None


def fetch_project_images(project, refresh: bool = False) -> list[dict]:
    """Every image in the project, deduplicated by id.

    Repeats search_all() passes until the id set stops growing — see
    SEARCH_STABLE_PASSES for why a single pass is not enough. The result is
    cached for the run because both the backfill index and the tag sidecar need
    it and it costs several round trips.
    """
    global _PROJECT_IMAGES
    if _PROJECT_IMAGES is not None and not refresh:
        return _PROJECT_IMAGES

    by_id: dict[str, dict] = {}
    unchanged = 0
    for pass_number in range(1, SEARCH_MAX_PASSES + 1):
        before = len(by_id)
        for page in project.search_all(
            fields=["id", "name", "tags", "split"], limit=SEARCH_PAGE_LIMIT
        ):
            for row in page:
                if row.get("id") and row.get("name"):
                    by_id[row["id"]] = row
        gained = len(by_id) - before
        unchanged = unchanged + 1 if gained == 0 else 0
        if unchanged >= SEARCH_STABLE_PASSES:
            break
        if gained:
            print(f"  search pass {pass_number}: {len(by_id)} unique images (+{gained})")
    else:
        print(
            f"warning: search_all still found new images after {SEARCH_MAX_PASSES} "
            "passes; the image list may be incomplete"
        )

    _PROJECT_IMAGES = list(by_id.values())
    return _PROJECT_IMAGES


def project_image_ids(project) -> dict[str, tuple[str, str]]:
    """Map stem -> (image id, filename) for every image in the project."""
    return {
        Path(row["name"]).stem: (row["id"], row["name"])
        for row in fetch_project_images(project)
    }


def load_tags() -> dict[str, list[str]]:
    """Read data/tags.json into {stem: [tag, ...]}, or {} when it is absent.

    A missing or unreadable file is not an error: --source local can run with no
    Roboflow credentials at all, and the split falls back to foreground/background
    strata only.
    """
    if not TAGS_PATH.exists():
        return {}
    try:
        return json.loads(TAGS_PATH.read_text(encoding="utf-8")).get("tags", {})
    except (OSError, json.JSONDecodeError):
        print(f"warning: could not read {TAGS_PATH}; splitting without season strata")
        return {}


def stem_season(stem: str, tags: dict[str, list[str]]) -> str:
    """The stem's capture season, or "untagged" when the tags do not give exactly one.

    A stem carrying two seasons is "untagged" rather than resolved to either: the tags
    disagree and guessing would put a mislabelled frame in a season stratum. Kept in
    step with season_map_from_tags() in dataset_analysis.py.
    """
    found = sorted(set(SEASONS) & set(tags.get(stem, [])))
    return found[0] if len(found) == 1 else "untagged"


def project_tags_by_stem(project) -> dict[str, list[str]]:
    """{stem: sorted tags} for every image in the project.

    Stems whose duplicate uploads disagree on tags get the union, so a disagreement
    surfaces as an image carrying two seasons -- which stem_season() then refuses to
    resolve -- rather than being silently decided here. Cheap to call repeatedly:
    fetch_project_images() caches for the run.
    """
    merged: dict[str, set[str]] = {}
    for row in fetch_project_images(project):
        stem = Path(row["name"]).stem
        merged.setdefault(stem, set()).update(row.get("tags") or [])
    return {stem: sorted(tags) for stem, tags in sorted(merged.items())}


def write_tags_json(project) -> None:
    """Write data/tags.json: the project's per-image tags, keyed by stem.

    This is the only place the tags are persisted (see TAGS_PATH).
    """
    tags_by_stem = project_tags_by_stem(project)

    payload = {
        "source": "roboflow project image tags",
        "generated": _stamp(time.time()),
        "images": len(tags_by_stem),
        "tags": tags_by_stem,
    }
    TAGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TAGS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    counts: dict[str, int] = {}
    for tags in tags_by_stem.values():
        for tag in tags:
            counts[tag] = counts.get(tag, 0) + 1
    summary = ", ".join(f"{tag}={n}" for tag, n in sorted(counts.items(), key=lambda kv: -kv[1]))
    print(f"wrote {TAGS_PATH} ({len(tags_by_stem)} images; {summary})")


def backfill_images(project, stems: list[str], dry_run: bool) -> dict[str, Path]:
    """Fetch originals for stems missing from images/, return {stem: new path}.

    New annotation jobs add images to Roboflow, not to images/, so without this
    every newly annotated image would be dropped as an unmatched label. The
    downloaded file is the untouched original — exactly what images/ holds.
    """
    import requests

    index = project_image_ids(project)
    fetched: dict[str, Path] = {}
    for stem in stems:
        entry = index.get(stem)
        if entry is None:
            print(f"backfill: no project image named {stem}.* (label kept as leftover)")
            continue
        image_id, name = entry
        if dry_run:
            print(f"backfill [dry-run]: would fetch {name} -> {SOURCE_IMAGES_DIR}")
            fetched[stem] = SOURCE_IMAGES_DIR / name
            continue

        url = project.image(image_id).get("urls", {}).get("original")
        if not url:
            print(f"backfill: no original URL for {name} (label kept as leftover)")
            continue
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        SOURCE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        destination = SOURCE_IMAGES_DIR / name
        destination.write_bytes(response.content)
        print(f"backfill: {name} -> {destination}")
        fetched[stem] = destination
    return fetched


def strip_export_images(export_dir: Path) -> None:
    """Delete the export's images — only its labels are ever used.

    Roboflow ships images and labels together (no labels-only export), so they
    are downloaded and then dropped here rather than left on disk: the split
    pairs each label with the original image in images/.
    """
    for split in SPLITS:
        images_dir = export_dir / split / "images"
        if images_dir.is_dir():
            shutil.rmtree(images_dir)


def load_class_names(export_dir: Path) -> dict[int, str]:
    """Read {id: name} from an export's data.yaml (list or dict form)."""
    import yaml

    data = yaml.safe_load((export_dir / "data.yaml").read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        return {int(k): v for k, v in names.items()}
    return dict(enumerate(names))


def roboflow_stem(name: str) -> str:
    """Recover the original numeric stem from a Roboflow-mangled filename.

    Roboflow exports files as "<orig>_<ext>.rf.<hash>.<ext>" (e.g.
    "0001_jpg.rf.abc123.txt"); this returns "0001". Already-clean names
    like "0001.txt" pass through unchanged.
    """
    base = name.split(".rf.")[0]  # "0001_jpg.rf.abc123.txt" -> "0001_jpg"
    for suffix in ("_jpg", "_jpeg", "_png"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return Path(base).stem


# --------------------------------------------------------------------------- #
def download_roboflow_export(allow_generate: bool, force_generate: bool = False) -> tuple[Path, object]:
    """Resolve/generate a raw version, download it, return (export dir, project)."""
    cfg = roboflow_config()
    missing = [
        f"ROBOFLOW_{key.upper()}"
        for key in ("api_key", "workspace")
        if not cfg[key]
    ]
    if missing:
        raise SystemExit(
            f"missing in {ENV_PATH} (needed for --source roboflow): {', '.join(missing)}"
        )
    project = open_project(cfg)
    version_number = resolve_version(project, cfg, allow_generate, force=force_generate)
    export_dir = download_from_roboflow(ROBOFLOW_DOWNLOAD_DIR, project, version_number, cfg)
    strip_export_images(export_dir)

    # Last line of defence for the failure this whole staleness dance exists to
    # prevent: the export's data.yaml — which write_data_yaml turns into nc/names
    # — carries the class list frozen into the version, and a mismatch against
    # the project's live classes means every label id in the export is indexed
    # against the wrong taxonomy. Never train on that; regenerate instead.
    expected = sorted(project.classes)
    found = sorted(load_class_names(export_dir).values())
    if found != expected:
        mismatch = (
            f"version {version_number} exports {len(found)} classes {found}, "
            f"project has {len(expected)} {expected}"
        )
        if not allow_generate:
            raise SystemExit(f"{mismatch}; rerun without --no-generate to build a raw version")
        print(f"{mismatch} -> regenerating")
        version_number = generate_raw_version(project)
        export_dir = download_from_roboflow(ROBOFLOW_DOWNLOAD_DIR, project, version_number, cfg)
        strip_export_images(export_dir)
        found = sorted(load_class_names(export_dir).values())
        if found != expected:
            raise SystemExit(
                f"freshly generated version {version_number} still exports {found}, "
                f"expected {expected} — check the project's class list in Roboflow"
            )

    print(f"export classes ({len(found)}): {found}")
    return export_dir, project


def write_data_yaml(export_dir: Path) -> None:
    """Regenerate data/data.yaml from the export's class names + roboflow config."""
    names = load_class_names(export_dir)  # {id: name} from the export's data.yaml
    ordered = [names[i] for i in sorted(names)]
    cfg = roboflow_config()

    lines = [
        "train: ../train/images",
        "val: ../valid/images",
        "test: ../test/images",
        "",
        f"nc: {len(ordered)}",
        f"names: {ordered!r}",
        "",
        "roboflow:",
    ]
    for key in ("workspace", "project", "version"):
        if cfg.get(key):
            lines.append(f"  {key}: {cfg[key]}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {DATA_DIR / 'data.yaml'} (nc={len(ordered)})")


def build_roboflow_label_index(export_dir: Path) -> dict[str, Path]:
    """Index every export label by its renamed numeric stem -> source path.

    Labels are not copied/renamed on disk here; the numeric stem is resolved in
    memory and copy_sample writes each label out as `<stem>.txt` when it lands
    in a split, so the rename happens implicitly.
    """
    label_index: dict[str, Path] = {}
    for split in SPLITS:
        labels_dir = export_dir / split / "labels"
        if not labels_dir.is_dir():
            continue
        for label_path in sorted(labels_dir.glob("*.txt")):
            stem = roboflow_stem(label_path.name)
            if stem in label_index:
                raise SystemExit(
                    f"duplicate label stem after rename: '{stem}' "
                    f"({label_index[stem].name} and {label_path.name}).\n"
                    "This means the Roboflow version has AUGMENTATION enabled: "
                    "several augmented labels collapse to one original image, and "
                    "they cannot be paired with the single original in images/.\n"
                    "Fix: generate a Roboflow version with 0 augmentations "
                    "(preprocessing/resize is fine — YOLO coords are normalized) "
                    "and set ROBOFLOW_VERSION to it."
                )
            label_index[stem] = label_path
    return label_index


def save_leftover_labels(label_index: dict[str, Path], missing: list[str]) -> None:
    """Keep only the unmatched labels in LEFTOVER_LABELS_DIR (renamed)."""
    LEFTOVER_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    for stale in LEFTOVER_LABELS_DIR.glob("*.txt"):
        stale.unlink()  # drop leftovers from a previous run
    for stem in missing:
        shutil.copy2(label_index[stem], LEFTOVER_LABELS_DIR / f"{stem}.txt")
    print(f"leftover (unmatched) labels: {len(missing)} -> {LEFTOVER_LABELS_DIR}")


def build_image_index(images_dir: Path) -> dict[str, Path]:
    image_index: dict[str, Path] = {}
    for image_path in sorted(images_dir.glob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        stem = image_path.stem
        existing = image_index.get(stem)
        if existing is not None:
            raise SystemExit(
                f"duplicate image stem '{stem}': {existing} and {image_path}"
            )
        image_index[stem] = image_path

    return image_index


def build_label_index(labels_dir: Path) -> dict[str, Path]:
    label_index: dict[str, Path] = {}
    for label_path in sorted(labels_dir.glob("*.txt")):
        stem = label_path.stem
        if stem in label_index:
            raise SystemExit(f"duplicate label stem found: {stem}")
        label_index[stem] = label_path

    return label_index


def split_items(items: list[str], train_ratio: float, val_ratio: float, test_ratio: float, seed: int) -> tuple[list[str], list[str], list[str]]:
    if not items:
        return [], [], []

    if not abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-9:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    shuffled = items[:]
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_count = int(round(total * train_ratio))
    val_count = int(round(total * val_ratio))

    if train_count + val_count > total:
        overflow = train_count + val_count - total
        if val_count >= overflow:
            val_count -= overflow
        else:
            train_count -= overflow - val_count
            val_count = 0

    test_count = total - train_count - val_count

    train_items = shuffled[:train_count]
    val_items = shuffled[train_count:train_count + val_count]
    test_items = shuffled[train_count + val_count:train_count + val_count + test_count]
    return train_items, val_items, test_items


def stratified_split(
    matched: list[str],
    is_background: dict[str, bool],
    tags: dict[str, list[str]],
    location_of: dict[str, str] | None = None,
) -> dict[str, tuple[list[str], list[str]]]:
    """Split within (season x foreground/background) strata, never splitting a site.

    Returns {split: (foreground stems, background stems)}.

    Stratifying on season and background at once, rather than on either alone, is the
    point. A season-blind split put winter at 34% of test against 27% of the data.
    Season and background are also correlated, so holding one fixed still lets the
    other drift.

    `location_of` adds the constraint that matters most: every image of one capture
    site goes to one split. The drone orbits a junction for tens of frames, so
    without it the *same intersection* sits in train and test -- 17 of 20 known sites
    did -- and a detector scores on frames it has effectively already seen. That also
    manufactured the class-co-occurrence structure, because a site has a fixed
    layout: one location was 60 of its 72 frames roundabout+x_intersection.

    Grouping and exact stratification cannot both hold: a site spans several strata
    and cannot be divided, so the per-stratum split_items() call gives way to a
    greedy assignment -- biggest group first, each to whichever split is furthest
    below its target across the strata that group occupies. Biggest-first is what
    keeps it honest: the largest site is 6.1% of the dataset against a 15% test
    target, so a large group placed late would overshoot with nothing left to
    compensate. Images with no known site stay singletons and so still split freely.

    With no tags at all (--source local and no data/tags.json) this degrades to the
    foreground/background split that preceded it rather than failing.
    """
    if not tags:
        print("no season tags available -> splitting on foreground/background only")

    stratum_of = {
        stem: (stem_season(stem, tags) if tags else "all",
               "bg" if is_background[stem] else "fg")
        for stem in matched
    }
    strata = sorted({stratum_of[stem] for stem in matched})
    targets = dict(zip(SPLITS, (TRAIN_RATIO, VAL_RATIO, TEST_RATIO)))

    # An unknown location is not a group: those stems each become their own, so
    # they are placed as freely as before rather than all landing together.
    groups: dict[str, list[str]] = {}
    for stem in sorted(matched):
        site = (location_of or {}).get(stem)
        key = f"loc:{site}" if site and site != "unknown" else f"img:{stem}"
        groups.setdefault(key, []).append(stem)

    # Deterministic order: size first, then a seeded shuffle to break ties without
    # letting stem order decide, then the key so the result is fully reproducible.
    order = sorted(groups)
    random.Random(SEED).shuffle(order)
    order.sort(key=lambda key: -len(groups[key]))

    assigned: dict[str, str] = {}
    placed = {split: Counter() for split in SPLITS}
    wanted = {split: Counter({s: targets[split] * sum(
        1 for stem in matched if stratum_of[stem] == s) for s in strata})
        for split in SPLITS}

    for key in order:
        members = groups[key]
        profile = Counter(stratum_of[stem] for stem in members)
        # Place the group where it does least damage to the targets, scored rather
        # than guessed: cost is the chi-square-like sum of squared deviations from
        # each stratum's target, and the group goes to whichever split's cost rises
        # least. Dividing by the target is what makes the scales comparable -- a
        # raw shortfall lets a 367-image stratum drown out a 13-image one (which
        # emptied autumn/bg into train entirely), while a purely relative one
        # ignores the big strata and drags the overall ratio off 70/15/15. The
        # squared form penalises a split that is already past its target, so the
        # global ratio falls out of the per-stratum objective instead of needing a
        # second rule.
        def cost_increase(split: str) -> tuple[float, str]:
            delta = 0.0
            for stratum, count in profile.items():
                target = max(1.0, wanted[split][stratum])
                before = placed[split][stratum] - wanted[split][stratum]
                delta += ((before + count) ** 2 - before ** 2) / target
            return (delta, split)

        split = min(SPLITS, key=cost_increase)
        assigned[key] = split
        placed[split].update(profile)

    per_split: dict[str, tuple[list[str], list[str]]] = {s: ([], []) for s in SPLITS}
    for key, split in assigned.items():
        for stem in groups[key]:
            per_split[split][1 if is_background[stem] else 0].append(stem)
    for split in SPLITS:
        per_split[split][0].sort()
        per_split[split][1].sort()

    sites = sum(1 for key in groups if key.startswith("loc:"))
    print(f"grouped split: {len(groups)} groups ({sites} capture sites, "
          f"{len(groups) - sites} ungrouped images), no site spans a split")
    empty: list[str] = []
    for stratum in strata:
        total = sum(1 for stem in matched if stratum_of[stem] == stratum)
        counts = ", ".join(f"{s}={placed[s][stratum]}" for s in SPLITS)
        print(f"stratum {stratum[0]}/{stratum[1]}: n={total} -> {counts}")
        empty += [f"{stratum[0]}/{stratum[1]} missing from {s}"
                  for s in SPLITS if not placed[s][stratum]]
    if empty:
        # Grouping can starve a small stratum outright: if its images live in a
        # handful of sites, reaching a split means dragging that whole site along
        # and distorting several larger strata to do it. Ungrouped, the stratum
        # would have divided cleanly -- so this is a real cost of the constraint,
        # and it is printed rather than buried because it silently removes a cell
        # from any per-season, per-split evaluation.
        print("warning: grouping left strata unrepresented -> "
              + "; ".join(empty)
              + "\n  (their images sit in too few sites to reach every split; "
                "coarsen the strata or accept the gap)")
    return per_split


def reset_output_dirs(dry_run: bool) -> None:
    for split in SPLITS:
        for kind in ("images", "labels"):
            target = DATA_DIR / split / kind
            if not dry_run and target.exists():
                shutil.rmtree(target)
            if not dry_run:
                target.mkdir(parents=True, exist_ok=True)


def copy_sample(
    stem: str,
    split: str,
    image_index: dict[str, Path],
    label_index: dict[str, Path],
    dry_run: bool,
) -> bool:
    image_path = image_index.get(stem)
    label_path = label_index[stem]

    if image_path is None:
        print(f"skip: no image found for label {stem}.txt")
        return False

    is_background = label_path.stat().st_size == 0
    tag = "background" if is_background else "labeled"
    print(f"copy [{tag}]: {image_path.name} + {label_path.name} -> {split}")

    if dry_run:
        return True

    image_dst = DATA_DIR / split / "images" / image_path.name
    shutil.copy2(image_path, image_dst)

    label_dst = DATA_DIR / split / "labels" / f"{stem}.txt"
    shutil.copy2(label_path, label_dst)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Match .draft labels to images/ originals and copy into train/valid/test."
    )
    parser.add_argument(
        "--source",
        choices=["local", "roboflow"],
        default=SOURCE,
        help=(
            "'local' uses labels already in codebase/.draft/labels; 'roboflow' "
            "downloads the Roboflow export first and flattens+renames its labels "
            f"(default: {SOURCE})."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions without changing files.")
    parser.add_argument(
        "--no-generate",
        action="store_true",
        help=(
            "Fail instead of generating a new raw Roboflow version when the pinned "
            "ROBOFLOW_VERSION is stale (augmented, missing, or built from a "
            "different number of images than the project now holds)."
        ),
    )
    parser.add_argument(
        "--force-generate",
        action="store_true",
        help=(
            "Always generate a fresh Roboflow version instead of reusing the pinned "
            "one. Use this after editing annotations in the Roboflow UI: an in-place "
            "annotation edit changes neither the image count, the class list, nor "
            "project.updated, so no automatic check can detect it."
        ),
    )
    parser.add_argument(
        "--no-backfill",
        action="store_true",
        help=(
            "Do not download originals from Roboflow for labels with no images/ "
            "image; leave them as leftovers instead."
        ),
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help=(
            "Rebuild data/metadata.json (and data/tags.json with --source roboflow) "
            "from the dataset already in data/, without downloading, re-splitting or "
            "re-copying anything. Use this to pick up tags edited in Roboflow: tags "
            "change often, the split should not, and a full run reassigns every image "
            "to a new split."
        ),
    )
    return parser.parse_args()


def split_from_disk() -> tuple[dict[str, str], dict[str, Path], dict[str, Path]]:
    """Read the split that already exists in data/: (split_of, images, labels).

    The manifest describes the dataset as it stands on disk, so --metadata-only takes
    the split from there rather than recomputing it. That matters because the split
    in data/ is not what stratified_split() would produce today -- it was built at an
    earlier train/val/test ratio -- and refreshing metadata must not silently reshuffle
    it.
    """
    split_of: dict[str, str] = {}
    image_index: dict[str, Path] = {}
    label_index: dict[str, Path] = {}

    for split in SPLITS:
        images_dir = DATA_DIR / split / "images"
        if not images_dir.is_dir():
            raise SystemExit(f"no dataset on disk: {images_dir} not found")
        for image_path in sorted(images_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            stem = image_path.stem
            label_path = DATA_DIR / split / "labels" / f"{stem}.txt"
            if not label_path.exists():
                raise SystemExit(f"{image_path} has no label at {label_path}")
            split_of[stem] = split
            image_index[stem] = image_path
            label_index[stem] = label_path

    if not split_of:
        raise SystemExit(f"no images found under {DATA_DIR}")
    return split_of, image_index, label_index


def main() -> None:
    args = parse_args()

    if args.metadata_only:
        split_of, image_index, label_index = split_from_disk()
        project = open_project(roboflow_config()) if args.source == "roboflow" else None
        tags = project_tags_by_stem(project) if project is not None else load_tags()
        if project is not None and not args.dry_run:
            write_tags_json(project)
        write_metadata(
            split_of,
            image_index,
            label_index,
            tags,
            season_of=lambda stem: stem_season(stem, tags),
            seasons=SEASONS,
            dry_run=args.dry_run,
        )
        return

    export_dir: Path | None = None
    project = None
    if args.source == "roboflow":
        export_dir, project = download_roboflow_export(
            allow_generate=not args.no_generate,
            force_generate=args.force_generate,
        )

    if not SOURCE_IMAGES_DIR.exists():
        raise SystemExit(f"images directory not found: {SOURCE_IMAGES_DIR}")

    image_index = build_image_index(SOURCE_IMAGES_DIR)
    if export_dir is not None:
        label_index = build_roboflow_label_index(export_dir)
    else:
        if not SOURCE_LABELS_DIR.exists():
            raise SystemExit(f"labels directory not found: {SOURCE_LABELS_DIR}")
        label_index = build_label_index(SOURCE_LABELS_DIR)

    missing = [stem for stem in label_index if stem not in image_index]
    # Labels from newly annotated images have no images/ original yet; pull them
    # down so new annotation jobs flow straight into the split.
    if missing and project is not None and not args.no_backfill:
        print(f"{len(missing)} labels have no images/ image -> backfilling from Roboflow")
        image_index.update(backfill_images(project, missing, args.dry_run))
        missing = [stem for stem in label_index if stem not in image_index]

    matched = [stem for stem in label_index if stem in image_index]
    if missing:
        print(f"warning: {len(missing)} labels have no matching image (skipped)")

    # Empty label files are background/negative samples.
    is_background = {stem: label_index[stem].stat().st_size == 0 for stem in matched}
    foreground = [stem for stem in matched if not is_background[stem]]
    background = [stem for stem in matched if is_background[stem]]

    tags = project_tags_by_stem(project) if project is not None else load_tags()

    # Locations have to exist BEFORE the split, because the split is grouped on
    # them; write_metadata() clusters them too, but it runs after the copy. Resolve
    # once here and hand the telemetry down so the originals are read a single time.
    telemetry = resolve_telemetry(matched, image_index)
    coords = {stem: (values["lat"], values["lon"])
              for stem, values in telemetry.items()
              if values.get("geo_source") == "xmp"}
    location_of = cluster_locations(coords)
    print(f"sites: {len(set(location_of.values()))} clusters over {len(coords)} "
          f"located images ({len(matched) - len(coords)} without a location)")

    per_split = stratified_split(matched, is_background, tags, location_of)

    reset_output_dirs(args.dry_run)

    copied = {split: 0 for split in SPLITS}
    for split in SPLITS:
        fg_stems, bg_stems = per_split[split]
        for stem in fg_stems + bg_stems:
            if copy_sample(stem, split, image_index, label_index, args.dry_run):
                copied[split] += 1

    print(
        "Split complete: "
        f"labels={len(label_index)}, matched={len(matched)}, missing={len(missing)}, "
        f"foreground={len(foreground)}, background={len(background)}"
    )
    for split in SPLITS:
        fg_stems, bg_stems = per_split[split]
        print(
            f"{split}: labeled={len(fg_stems)}, background={len(bg_stems)}, "
            f"total={len(fg_stems) + len(bg_stems)}, copied={copied[split]}"
        )

    # The manifest of everything a YOLO label file cannot hold. Written on the
    # --source local path too, so a run without Roboflow credentials still refreshes
    # it from data/tags.json and the images' own XMP.
    split_of = {
        stem: split
        for split in SPLITS
        for stem in per_split[split][0] + per_split[split][1]
    }
    records = write_metadata(
        split_of,
        image_index,
        label_index,
        tags,
        season_of=lambda stem: stem_season(stem, tags),
        seasons=SEASONS,
        dry_run=args.dry_run,
        telemetry=telemetry,
    )

    # The grouped split exists to make this impossible, so a violation means the
    # grouping silently stopped working -- which is exactly how the dataset reached
    # the state that motivated it. Fail rather than print a warning nobody reads.
    leaked = split_leakage(records)
    if leaked:
        raise SystemExit(
            "site leakage: these capture sites span more than one split, so the "
            "same intersection is in train and test:\n"
            + "\n".join(f"  {site}: {', '.join(splits)}"
                        for site, splits in sorted(leaked.items()))
            + "\nstratified_split() groups on location_id to prevent this; if "
              "locations changed after the split was made, re-run dataset_prepare.py."
        )
    sites = {r["location_id"] for r in records.values()} - {"unknown"}
    print(f"site leakage: none ({len(sites)} sites, each within one split)")

    if export_dir is not None:
        if not args.dry_run:
            # Regenerate data/data.yaml, persist the project's image tags (the
            # export carries none), keep only the unmatched labels, and drop the
            # raw export (images/labels).
            write_data_yaml(export_dir)
            write_tags_json(project)
            save_leftover_labels(label_index, missing)
        shutil.rmtree(export_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
