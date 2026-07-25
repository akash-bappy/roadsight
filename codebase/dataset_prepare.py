from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
SEED = 42

# Default source when --source is not passed. "local" uses labels already in
# codebase/data/.draft/labels; "roboflow" downloads the export and rebuilds them.
SOURCE = "roboflow"  # "local" or "roboflow"

# Roboflow export coordinates. Everything comes from .env so no secrets live in
# this file. ROBOFLOW_PROJECT falls back to "roadsight"; API key and workspace
# must be set in .env for --source roboflow. ROBOFLOW_VERSION is managed by this
# script: it is generated on demand and written back to .env.
ROBOFLOW_PROJECT_DEFAULT = "roadsight"
ROBOFLOW_FORMAT = "yolov8"
# A "raw" version: one output per source image, pixels untouched. Augmentation is
# done at train time (see train.py), and baking it in here would both break the
# stem -> archive/ pairing and leak variants of one photo across splits. Empty
# preprocessing also means no auto-orient, which matters because the labels are
# paired back to the untouched originals in archive/.
RAW_VERSION_SETTINGS = {"augmentation": {}, "preprocessing": {}}

# This file lives in codebase/, so ROOT_DIR *is* codebase/ — archive images, the
# dataset and the .draft scratch area all sit next to it.
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
# Scratch area (gitignored): source labels, the temp export, leftover labels.
DRAFT_DIR = ROOT_DIR / ".draft"
SOURCE_LABELS_DIR = DRAFT_DIR / "labels"
# Temp raw Roboflow export (yolov8 layout) for --source roboflow. Its images are
# dropped as soon as it is extracted and the whole directory is deleted after the
# split — only the labels are used, paired against archive/ originals.
ROBOFLOW_DOWNLOAD_DIR = DRAFT_DIR / "_roboflow"
# Unmatched (leftover) Roboflow labels — those with no archive/ image — are kept
# here after the split.
LEFTOVER_LABELS_DIR = DRAFT_DIR / "leftover"
ENV_PATH = ROOT_DIR / ".env"
# Images live under codebase/archive/... (scanned recursively). Drop new
# datasets anywhere under archive/ and rerun to include them.
SOURCE_IMAGES_DIR = ROOT_DIR / "archive"
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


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


def find_version_info(project, version_number: str) -> dict | None:
    """Return the raw version dict for version_number, or None if absent."""
    if not version_number:
        return None
    for info in project.get_version_information():
        if Path(info["id"]).name == str(version_number):
            return info
    return None


def resolve_version(project, cfg: dict[str, str], allow_generate: bool) -> str:
    """Return the version number to export, generating a raw one when stale.

    The pinned ROBOFLOW_VERSION is reused as-is unless it is missing, augmented,
    or built from a different number of source images than the project now holds
    — i.e. whenever new annotation jobs have landed. Because raw versions apply
    no augmentation, a version's image count equals its source-image count, so
    comparing it against project.images is a direct "has the data changed?" test.
    """
    pinned = cfg["version"]
    info = find_version_info(project, pinned)
    project_images = project.images

    if info is None:
        reason = f"ROBOFLOW_VERSION={pinned!r} not found in project" if pinned else "no ROBOFLOW_VERSION set"
    elif info.get("augmentation"):
        reason = f"version {pinned} has augmentation enabled"
    elif info.get("images") != project_images:
        reason = f"version {pinned} covers {info.get('images')} images, project now has {project_images}"
    else:
        print(f"using Roboflow version {pinned} ({project_images} images, no augmentation)")
        return pinned

    if not allow_generate:
        raise SystemExit(f"{reason}; rerun without --no-generate to build a raw version")

    print(f"{reason} -> generating a raw version ({project_images} images)")
    new_version = str(project.generate_version(RAW_VERSION_SETTINGS))
    set_env_value(ENV_PATH, "ROBOFLOW_VERSION", new_version)
    print(f"generated version {new_version}; wrote ROBOFLOW_VERSION={new_version} to {ENV_PATH}")
    return new_version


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


def project_image_ids(project) -> dict[str, tuple[str, str]]:
    """Map stem -> (image id, filename) for every image in the project.

    search_all() paginates by offset and is not perfectly stable — on a 702-image
    project it returned one id twice and skipped another — so results are keyed by
    id and deduplicated rather than counted on.
    """
    by_stem: dict[str, tuple[str, str]] = {}
    seen: set[str] = set()
    for page in project.search_all(fields=["id", "name"], limit=200):
        for row in page:
            image_id, name = row.get("id"), row.get("name")
            if not image_id or not name or image_id in seen:
                continue
            seen.add(image_id)
            by_stem[Path(name).stem] = (image_id, name)
    return by_stem


def backfill_images(project, stems: list[str], dry_run: bool) -> dict[str, Path]:
    """Fetch originals for stems missing from archive/, return {stem: new path}.

    New annotation jobs add images to Roboflow, not to archive/, so without this
    every newly annotated image would be dropped as an unmatched label. The
    downloaded file is the untouched original — exactly what archive/ holds.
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
    pairs each label with the original image in archive/.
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
def download_roboflow_export(allow_generate: bool) -> tuple[Path, object]:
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
    version_number = resolve_version(project, cfg, allow_generate)
    export_dir = download_from_roboflow(ROBOFLOW_DOWNLOAD_DIR, project, version_number, cfg)
    strip_export_images(export_dir)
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
                    "they cannot be paired with the single original in archive/.\n"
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
    for image_path in sorted(images_dir.rglob("*")):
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
        description="Match .draft labels to archive images and copy into train/valid/test."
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
        "--no-backfill",
        action="store_true",
        help=(
            "Do not download originals from Roboflow for labels with no archive/ "
            "image; leave them as leftovers instead."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    export_dir: Path | None = None
    project = None
    if args.source == "roboflow":
        export_dir, project = download_roboflow_export(allow_generate=not args.no_generate)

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
    # Labels from newly annotated images have no archive/ original yet; pull them
    # down so new annotation jobs flow straight into the split.
    if missing and project is not None and not args.no_backfill:
        print(f"{len(missing)} labels have no archive/ image -> backfilling from Roboflow")
        image_index.update(backfill_images(project, missing, args.dry_run))
        missing = [stem for stem in label_index if stem not in image_index]

    matched = [stem for stem in label_index if stem in image_index]
    if missing:
        print(f"warning: {len(missing)} labels have no matching image (skipped)")

    # Empty label files are background/negative samples; split them separately
    # so they are distributed proportionally across train/valid/test.
    foreground = [stem for stem in matched if label_index[stem].stat().st_size > 0]
    background = [stem for stem in matched if label_index[stem].stat().st_size == 0]

    fg_train, fg_valid, fg_test = split_items(foreground, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED)
    bg_train, bg_valid, bg_test = split_items(background, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED + 1)

    per_split = {
        "train": (fg_train, bg_train),
        "valid": (fg_valid, bg_valid),
        "test": (fg_test, bg_test),
    }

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

    if export_dir is not None:
        if not args.dry_run:
            # Regenerate data/data.yaml, keep only the unmatched labels, and
            # drop the raw export (images/labels).
            write_data_yaml(export_dir)
            save_leftover_labels(label_index, missing)
        shutil.rmtree(export_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
