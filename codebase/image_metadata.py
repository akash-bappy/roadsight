"""Per-image metadata for the prepared dataset.

A YOLO label file holds `class cx cy w h` and nothing else, so every property of an
image that is not a box -- capture season, crosswalk presence, where the drone was
flying and how high -- has nowhere to live in `data/<split>/labels/`. This module
collects those properties into `data/metadata.json`, one record per image in the
split, written by dataset_prepare.py and read by dataset_analysis.py and
eval_attributes.py.

Two sources feed it:

* Roboflow image tags, already fetched by dataset_prepare.write_tags_json() and
  cached verbatim in data/tags.json. A Roboflow *version export* carries no tags at
  all, which is why they have to be pulled from the project separately.
* The DJI XMP packet. Only some images/ JPEGs still carry one: dataset_ingest.py's
  resize goes through PIL, which drops the packet, so an ingested image arrives
  without telemetry even though its original had it. The originals are still on
  disk, and images/**/ingest_log.csv maps each renamed stem back to the file it
  came from, so resolve_telemetry() reads the original whenever the ingested copy
  comes back empty. That lifts coverage from 394 images to roughly 884 of 1186.
  The remainder pre-date the ingest log and are recorded with geo_source="none"
  rather than guessed at.

  Telemetry matters beyond description: dataset_prepare.py clusters these
  coordinates into capture sites and splits on them, so an image without a
  location is an image whose near-duplicates can straddle train and test.

The XMP is a read-only *source*, never a store: nothing here writes metadata back
into an image. dataset_prepare.reset_output_dirs() deletes and re-copies every image
in data/ on each run, so embedded fields would not survive, and images/ is
gitignored, so they would never reach the committed dataset either.
"""

from __future__ import annotations

import csv
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
# The raw capture tree sits at the repo root beside codebase/, not inside it:
# it was codebase/archive/ until it was renamed and moved up one level.
IMAGES_DIR = ROOT_DIR.parent / "images"
# Resolved-from-original telemetry, cached because the sources are 20 MP JPEGs.
# Scratch, not a source of record: deleting it costs one slow run, nothing else.
TELEMETRY_CACHE_PATH = ROOT_DIR / ".draft" / "telemetry_cache.json"
# The dataset manifest. One JSON laid out like data/tags.json -- provenance keys at
# the top, per-image payload under "metadata" -- so the two sidecars beside the
# labels are read the same way, and a record keeps real types (bool, int, float,
# null, list of tags) instead of the strings a CSV would force every consumer to
# re-parse.
METADATA_PATH = DATA_DIR / "metadata.json"

# DJI XMP attribute -> (column, decimals used when writing the CSV). The
# misspelling in `GpsLongtitude` is DJI's, not a typo here: it is what the firmware
# writes, and every image in this dataset uses it. See _parse_geo() for why a
# correctly spelled longitude is treated as an error rather than silently skipped.
XMP_FIELDS: dict[str, tuple[str, int]] = {
    "GpsLatitude": ("lat", 8),
    "GpsLongtitude": ("lon", 8),
    "AbsoluteAltitude": ("abs_alt_m", 2),
    "RelativeAltitude": ("rel_alt_m", 2),
    "GimbalPitchDegree": ("gimbal_pitch_deg", 2),
    "GimbalYawDegree": ("gimbal_yaw_deg", 2),
    "FlightYawDegree": ("flight_yaw_deg", 2),
}

# Images within this distance of each other are one location. The flights orbit a
# single intersection for tens of frames, so the clusters are far tighter than this;
# 75 m is wide enough to absorb GPS drift across a pass and narrow enough that two
# adjacent intersections do not merge.
LOCATION_RADIUS_M = 75.0
# Relative altitude bands, upper-exclusive. The edges are drawn between the flight
# altitudes actually present (modes at roughly 20 m, 50 m and 90 m), not on a round
# grid, so no band straddles a mode.
ALT_BANDS: tuple[tuple[float, str], ...] = (
    (40.0, "low_lt40m"),
    (70.0, "mid_40to70m"),
    (math.inf, "high_ge70m"),
)

EARTH_RADIUS_M = 6371008.8


# --------------------------------------------------------------------------- #
# XMP extraction
# --------------------------------------------------------------------------- #
def read_xmp(path: Path) -> str:
    """The raw XMP packet of a JPEG, or "" when it carries none.

    Pillow exposes the packet on Image.info without decoding the pixels, so this
    stays cheap enough to run over the whole dataset on every prepare.
    """
    from PIL import Image

    with Image.open(path) as image:
        packet = image.info.get("xmp") or b""
    if isinstance(packet, bytes):
        return packet.decode("utf-8", "ignore")
    return str(packet)


def _attr(text: str, name: str) -> str | None:
    match = re.search(rf'{re.escape(name)}\s*=\s*"([^"]*)"', text)
    return match.group(1) if match else None


def _parse_geo(text: str, path: Path) -> dict[str, float]:
    """The drone-dji telemetry fields, or {} when the packet has no GPS fix."""
    values: dict[str, float] = {}
    for key, (column, _) in XMP_FIELDS.items():
        raw = _attr(text, f"drone-dji:{key}")
        if raw is None:
            continue
        try:
            # DJI signs its altitudes and angles ("+120.42"); float() handles it.
            values[column] = float(raw)
        except ValueError:
            raise ValueError(f"{path}: drone-dji:{key} is not a number: {raw!r}")

    if "lat" in values and "lon" not in values:
        # Newer firmware spells GpsLongitude correctly. Rather than emit a row with
        # a latitude and no longitude -- which clusters into nonsense -- fail loudly
        # so XMP_FIELDS gets the second spelling added.
        raise ValueError(
            f"{path}: has drone-dji:GpsLatitude but no drone-dji:GpsLongtitude. "
            "If this file spells it 'GpsLongitude', add that spelling to XMP_FIELDS."
        )
    return values


def _captured_at(text: str, path: Path) -> str | None:
    """Full capture timestamp as ISO 8601, or None.

    xmp:CreateDate carries only the date. The trailing 14 digits of
    drone-dji:PhotoDiff are the YYYYMMDDhhmmss of the same exposure, so the time of
    day is recoverable -- but only when the two agree, which is checked here rather
    than assumed. On disagreement the date alone is returned; a wrong time of day is
    worse than a missing one for a daylight-conditions analysis.
    """
    create_date = _attr(text, "xmp:CreateDate")
    photo_diff = _attr(text, "drone-dji:PhotoDiff") or ""
    stamp = re.search(r"(\d{14})\s*$", photo_diff)
    if stamp is None:
        return create_date

    digits = stamp.group(1)
    date = f"{digits[0:4]}-{digits[4:6]}-{digits[6:8]}"
    clock = f"{digits[8:10]}:{digits[10:12]}:{digits[12:14]}"
    if create_date and create_date != date:
        return create_date
    return f"{date}T{clock}"


def image_telemetry(path: Path) -> dict[str, object]:
    """Everything recoverable from one image's XMP packet.

    Returns {"geo_source": "none"} for the images that carry no packet, so the caller
    never has to distinguish "absent" from "failed to parse".
    """
    text = read_xmp(path)
    if not text:
        return {"geo_source": "none"}

    row: dict[str, object] = _parse_geo(text, path)
    row["captured_at"] = _captured_at(text, path)
    row["camera_model"] = _attr(text, "tiff:Model")
    row["geo_source"] = "xmp" if "lat" in row else "none"
    return row


# APP1 carries both EXIF and XMP -- on a DJI frame that is GPS, capture time and the
# aircraft's serial-derived PhotoDiff. APP13 is Photoshop/IPTC. JFIF (APP0), ICC
# (APP2) and every coding segment are kept.
_STRIPPED_MARKERS = {0xE1, 0xED}


def strip_jpeg_metadata(src: Path, dst: Path) -> bool:
    """Copy a JPEG to dst without its EXIF/XMP/IPTC segments. True if any were dropped.

    Segment-level surgery, not a re-encode: everything from start-of-scan onward is
    copied byte for byte, so the decoded pixels -- and with them every label and
    every reported metric -- are identical to the source. The manifest withholds
    lat/lon by design, and that is worthless if the released JPEG still embeds them.
    The telemetry this discards has already been read into metadata.json from the
    images/ original, which is where resolve_telemetry() looks.
    """
    data = Path(src).read_bytes()
    if data[:2] != b"\xff\xd8":
        raise ValueError(f"{src}: not a JPEG (no SOI marker)")
    # An EXIF Orientation other than 1 means viewers rotate the pixels on display, and so
    # may the annotation tool. Dropping the tag would silently rotate the image against
    # its labels, so refuse rather than guess.
    from PIL import Image

    with Image.open(src) as image:
        orientation = image.getexif().get(0x0112, 1)
    if orientation != 1:
        raise ValueError(f"{src}: EXIF Orientation={orientation}; bake the rotation in "
                         "before stripping metadata")
    out, i, dropped = bytearray(data[:2]), 2, False
    while i < len(data):
        if data[i] != 0xFF:
            raise ValueError(f"{src}: malformed JPEG, expected a marker at byte {i}")
        while i + 1 < len(data) and data[i + 1] == 0xFF:  # fill bytes before a marker
            i += 1
        marker = data[i + 1]
        if marker == 0xDA:  # start of scan: entropy-coded data follows, copy verbatim
            out += data[i:]
            break
        length = int.from_bytes(data[i + 2:i + 4], "big")
        segment = data[i:i + 2 + length]
        if marker in _STRIPPED_MARKERS:
            dropped = True
        else:
            out += segment
        i += 2 + length
    Path(dst).write_bytes(bytes(out))
    return dropped


# --------------------------------------------------------------------------- #
# Derived fields
# --------------------------------------------------------------------------- #
def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def alt_band(rel_alt_m: float | None) -> str:
    if rel_alt_m is None:
        return "unknown"
    for upper, name in ALT_BANDS:
        if rel_alt_m < upper:
            return name
    return ALT_BANDS[-1][1]


def cluster_locations(
    coords: dict[str, tuple[float, float]], radius_m: float = LOCATION_RADIUS_M
) -> dict[str, str]:
    """Group stems by capture site: {stem: "loc_001"}.

    Leader clustering against each cluster's running centroid: a stem joins the
    first cluster whose centroid is within radius_m, otherwise it starts one. This
    bounds a cluster's diameter at roughly 2*radius_m, which is what makes it mean
    "one intersection".

    Single-link (nearest *member* rather than centroid) was tried first and is wrong
    here: the drone films a continuous pass, consecutive frames are metres apart, so
    every site chains into its neighbour. It put 297 of the 394 geotagged images in
    one cluster across a 1.5 x 3.7 km survey area. Centroid linkage gives 20.

    Ids are assigned by sorted centroid position, not by encounter order, so adding
    images to the dataset does not renumber the existing locations. Stems absent
    from `coords` must not be passed in: 308 singleton "locations" would make a
    per-location breakdown meaningless, so image_rows() maps them to "unknown".
    """
    centroids: list[tuple[float, float]] = []
    members: list[list[str]] = []

    for stem in sorted(coords):
        lat, lon = coords[stem]
        for index, (clat, clon) in enumerate(centroids):
            if haversine_m(lat, lon, clat, clon) <= radius_m:
                count = len(members[index])
                centroids[index] = (
                    (clat * count + lat) / (count + 1),
                    (clon * count + lon) / (count + 1),
                )
                members[index].append(stem)
                break
        else:
            centroids.append((lat, lon))
            members.append([stem])

    order = sorted(range(len(members)), key=lambda i: centroids[i])
    width = max(3, len(str(len(members))))
    return {
        stem: f"loc_{rank + 1:0{width}d}"
        for rank, index in enumerate(order)
        for stem in members[index]
    }


def label_counts(label_path: Path) -> tuple[int, int]:
    """(n_boxes, background) for a YOLO label file."""
    text = label_path.read_text(encoding="utf-8") if label_path.exists() else ""
    n_boxes = sum(1 for line in text.splitlines() if line.strip())
    return n_boxes, int(n_boxes == 0)


def class_counts(label_path: Path) -> Counter:
    """{class_id: n_boxes} for a YOLO label file.

    The per-class counterpart to label_counts(), which only totals the rows. A
    background image yields an empty Counter rather than zeros, so a caller summing
    these never invents a class that the file does not mention -- which is what lets
    dataset_prepare.stratified_split() balance instances across splits without
    special-casing the empty label files.

    A row whose first field is not an integer is skipped: the geometry validation
    that reports malformed rows lives in dataset_analysis.parse_label_file(), and
    duplicating its error handling here would mean two places deciding what a broken
    label means.
    """
    text = label_path.read_text(encoding="utf-8") if label_path.exists() else ""
    counts: Counter = Counter()
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        try:
            counts[int(fields[0])] += 1
        except ValueError:
            continue
    return counts


# --------------------------------------------------------------------------- #
# The manifest
# --------------------------------------------------------------------------- #
BASE_FIELDS = ("split", "image", "background", "n_boxes", "season", "tags")
GEO_FIELDS = (
    "lat",
    "lon",
    "abs_alt_m",
    "rel_alt_m",
    "gimbal_pitch_deg",
    "gimbal_yaw_deg",
    "flight_yaw_deg",
    "captured_at",
    "camera_model",
    "alt_band",
    "location_id",
    "geo_source",
)
DECIMALS = {field: places for field, places in XMP_FIELDS.values()}
# Coordinates are resolved and then withheld. They are what clusters the capture
# sites, but the released manifest carries only the resulting `location_id`, never
# the position it was derived from: a precise capture position is the kind of detail
# GDPR data minimisation asks to leave out when nothing downstream needs it, and
# nothing does -- the split groups on the cluster id, dataset_analysis.py reports per
# site, and eval_attributes.py already treats lat/lon as ungroupable. The resolver
# still returns them (cluster_locations() takes coordinates, not ids), so this is a
# manifest-schema decision, not a change to what is read out of the XMP packet.
# Capture time is withheld as well: no split or evaluation needs it.
WITHHELD_FIELDS = ("lat", "lon", "captured_at")
MANIFEST_GEO_FIELDS = tuple(f for f in GEO_FIELDS if f not in WITHHELD_FIELDS)


def ingest_log_index() -> dict[str, dict[str, str]]:
    """{stem: log row} across every images/**/ingest_log.csv.

    dataset_ingest.py writes one log per batch recording `stem,source,...` for each
    renamed image, which is the only surviving link from a numeric stem back to the
    DJI original that still holds the XMP packet. Some logs are byte-identical
    copies of each other (the flat pool and the per-batch staging folder both hold
    one), so the first row for a stem wins and later duplicates are ignored.
    """
    index: dict[str, dict[str, str]] = {}
    for log in sorted(IMAGES_DIR.rglob("ingest_log.csv")):
        try:
            with log.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    stem = (row.get("stem") or "").strip()
                    if stem and stem not in index:
                        index[stem] = row
        except OSError:
            continue
    return index


def _cached_telemetry() -> dict[str, dict]:
    try:
        return json.loads(TELEMETRY_CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_telemetry(
    stems: Iterable[str], image_index: dict[str, Path]
) -> dict[str, dict[str, object]]:
    """{stem: telemetry}, falling back to the DJI original when the copy is bare.

    The ingested copy is tried first because it is small and already local. When it
    carries no packet the ingest log names the original, which does -- but those are
    20 MP files, so a resolved fallback is cached under `.draft/` keyed by the
    original's mtime and size. A source that changes invalidates its own entry; a
    stem that never needed the fallback is never cached.

    The cache is also read when the original is *gone* -- moved or deleted by
    dataset_ingest.py --move. That is the whole point of keeping it, and gating it
    behind the file it exists to avoid opening made it useless in exactly the state it
    was written for. Measured 2026-08-13: none of the 1186 split images still had
    their logged DJI source on disk, so 490 perfectly good cached readings were being
    discarded, dropping located images from 884 to 394 and capture sites from 56 to
    20. That is not a cosmetic loss -- an image with no location becomes its own group
    in stratified_split() and so may be split freely, and split_leakage() skips
    "unknown" entirely, so the images at risk are also the ones the audit cannot see.
    A stamp cannot be compared against a file that no longer exists, so the entry is
    taken as-is: it is the last reading of an image that can no longer change.
    """
    stems = list(stems)
    log = ingest_log_index()
    cache = _cached_telemetry()
    telemetry: dict[str, dict[str, object]] = {}
    fetched = 0

    for stem in stems:
        values = image_telemetry(image_index[stem])
        if values.get("geo_source") == "xmp":
            telemetry[stem] = values
            # Cache direct readings too. data/ copies are stripped of XMP on release
            # (strip_jpeg_metadata), so a later --metadata-only run over data/ would
            # otherwise find nothing for exactly these images.
            if cache.get(stem, {}).get("telemetry") != values:
                cache[stem] = {"stamp": "direct", "telemetry": values}
                fetched += 1
            continue

        row = log.get(stem)
        if row and row.get("lat") and row.get("lon"):
            # Logged at ingest time by the current dataset_ingest.py. Cheaper than
            # opening the original, and it still works once --move has deleted it.
            try:
                telemetry[stem] = {"lat": float(row["lat"]), "lon": float(row["lon"]),
                                   "captured_at": row.get("captured_at") or None,
                                   "geo_source": "xmp"}
                continue
            except ValueError:
                pass  # malformed column: fall through to reading the original

        source = ROOT_DIR / row["source"] if row and row.get("source") else None
        entry = cache.get(stem)
        if source is None or not source.is_file():
            # No original to read or re-validate against; a cached reading of it is
            # the best answer left, and strictly better than reporting no location.
            telemetry[stem] = entry["telemetry"] if entry and entry.get("telemetry") else values
            continue

        info = source.stat()
        stamp = f"{int(info.st_mtime)}:{info.st_size}"
        if not entry or entry.get("stamp") != stamp:
            entry = {"stamp": stamp, "telemetry": image_telemetry(source)}
            cache[stem] = entry
            fetched += 1
        telemetry[stem] = entry["telemetry"]

    if fetched:
        TELEMETRY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        TELEMETRY_CACHE_PATH.write_text(json.dumps(cache, indent=1, sort_keys=True),
                                        encoding="utf-8")
        print(f"telemetry: read {fetched} original(s) for stems whose ingested copy "
              f"lost its XMP -> {TELEMETRY_CACHE_PATH}")
    return telemetry


def image_records(
    split_of: dict[str, str],
    image_index: dict[str, Path],
    label_index: dict[str, Path],
    tags: dict[str, list[str]],
    season_of: Callable[[str], str],
    seasons: Iterable[str],
    telemetry: dict[str, dict[str, object]] | None = None,
) -> dict[str, dict[str, object]]:
    """Build the manifest: {stem: record}, one record per image in the split.

    Each record is flat rather than nesting the telemetry under a "geo" key. Flat
    means any field is a grouping key with no special cases -- eval_attributes.py
    slices on `season`, `alt_band` and `tag_crosswalk` through one code path -- and
    a record loads straight into a pandas row if anyone wants a dataframe.

    `season_of` and `seasons` are injected rather than imported so this module stays
    free of any dependency on dataset_prepare -- dataset_analysis.py already imports
    *from* dataset_prepare, and a cycle would break it. The caller passes
    dataset_prepare.stem_season and SEASONS, which remain the single definition of
    the season vocabulary and of how a tag set resolves to one.

    Telemetry is read from image_index[stem], the untouched images/ original,
    rather than the copy under data/. The two are byte-identical (copy_sample uses
    shutil.copy2) and this way the manifest does not depend on the copy having
    happened, so --dry-run reports the same numbers a real run would write.

    `telemetry` may be passed in when the caller has already resolved it --
    dataset_prepare.py needs the locations *before* it splits, so it resolves once
    and hands the result here rather than paying for a second pass over the
    originals.

    The coordinates in that telemetry cluster the capture sites and are then
    dropped: the record carries `location_id`, not lat/lon (see WITHHELD_FIELDS).
    """
    stems = sorted(split_of)

    # One boolean field per non-season tag, so a tag added in Roboflow becomes a
    # grouping key on the next prepare without anyone editing a list. The full tag
    # list is kept too; season has its own field already.
    extra_tags = sorted(
        {tag for stem in stems for tag in tags.get(stem, [])} - set(seasons)
    )

    if telemetry is None:
        telemetry = resolve_telemetry(stems, image_index)
    coords = {
        stem: (values["lat"], values["lon"])
        for stem, values in telemetry.items()
        if values.get("geo_source") == "xmp"
    }
    locations = cluster_locations(coords)

    records: dict[str, dict[str, object]] = {}
    for stem in stems:
        n_boxes, background = label_counts(label_index[stem])
        geo = telemetry[stem]
        stem_tags = sorted(tags.get(stem, []))

        record: dict[str, object] = {
            "split": split_of[stem],
            "image": image_index[stem].name,
            # JSON carries real types, so these stay bool/int/float/null instead of
            # the strings a CSV would force every consumer to re-parse.
            "background": bool(background),
            "n_boxes": n_boxes,
            "season": season_of(stem),
            "tags": stem_tags,
        }
        for tag in extra_tags:
            record[f"tag_{tag}"] = tag in stem_tags
        for field in MANIFEST_GEO_FIELDS:
            value = geo.get(field)
            # Rounded at write time so the committed file does not churn on float
            # noise between runs.
            record[field] = round(value, DECIMALS[field]) if field in DECIMALS and value is not None else value
        record["alt_band"] = alt_band(geo.get("rel_alt_m"))
        record["location_id"] = locations.get(stem, "unknown")
        record["geo_source"] = geo.get("geo_source", "none")

        records[stem] = record

    return records


def split_leakage(records: dict[str, dict[str, object]]) -> dict[str, list[str]]:
    """Location clusters that appear in more than one split: {location_id: [splits]}.

    stratified_split() groups by location, so this should be empty; dataset_prepare.main()
    raises SystemExit if it is not. Images whose location is "unknown" are skipped, so they
    are outside this audit (data/README.md).
    """
    seen: dict[str, set[str]] = {}
    for record in records.values():
        location = record["location_id"]
        if location != "unknown":
            seen.setdefault(location, set()).add(record["split"])
    return {loc: sorted(splits) for loc, splits in sorted(seen.items()) if len(splits) > 1}


def write_metadata(
    split_of: dict[str, str],
    image_index: dict[str, Path],
    label_index: dict[str, Path],
    tags: dict[str, list[str]],
    season_of: Callable[[str], str],
    seasons: Iterable[str],
    dry_run: bool = False,
    telemetry: dict[str, dict[str, object]] | None = None,
) -> dict[str, dict[str, object]]:
    """Write data/metadata.json; return the records.

    One file, laid out like data/tags.json: provenance keys at the top and the
    per-image payload under a single key. Anything reading it gets the counts and
    the generation stamp from the same load as the data.
    """
    records = image_records(split_of, image_index, label_index, tags, season_of,
                            seasons, telemetry)

    with_geo = sum(1 for r in records.values() if r["geo_source"] == "xmp")
    locations = {r["location_id"] for r in records.values()} - {"unknown"}
    leaked = split_leakage(records)

    print(
        f"metadata: {len(records)} images, {with_geo} with XMP telemetry "
        f"({len(records) - with_geo} without), {len(locations)} location clusters "
        f"at {LOCATION_RADIUS_M:.0f} m; {'/'.join(WITHHELD_FIELDS)} withheld"
    )
    if leaked:
        # Not an error: it describes the split that already exists on disk.
        examples = ", ".join(f"{loc}={'/'.join(splits)}" for loc, splits in list(leaked.items())[:3])
        print(
            f"note: {len(leaked)} of {len(locations)} locations span multiple splits "
            f"(e.g. {examples})"
        )

    if dry_run:
        print(f"dry-run: not writing {METADATA_PATH}")
        return records

    fields = sorted({field for record in records.values() for field in record})
    payload = {
        "source": "roboflow image tags (data/tags.json) + DJI XMP in the images",
        "generated": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "images": len(records),
        "fields": fields,
        "populated_by_field": {
            field: sum(1 for r in records.values() if r.get(field) not in (None, "", []))
            for field in fields
        },
        "geo_source_counts": {"xmp": with_geo, "none": len(records) - with_geo},
        # Stated rather than silent: a consumer that finds no coordinates should be
        # able to tell "withheld by design" from "the XMP never had them".
        "withheld_fields": list(WITHHELD_FIELDS),
        "location_radius_m": LOCATION_RADIUS_M,
        "locations": len(locations),
        "locations_spanning_splits": leaked,
        "metadata": records,
    }
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {METADATA_PATH} ({len(records)} images)")
    return records


def load_metadata(path: Path = METADATA_PATH) -> dict[str, dict[str, object]]:
    """Read data/metadata.json into {stem: record}, or {} when it is absent.

    Absent is not an error: --source local can run without ever contacting Roboflow,
    and dataset_analysis.py falls back to data/tags.json in that case.
    """
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("metadata", {})
    except (OSError, json.JSONDecodeError):
        print(f"warning: could not read {path}")
        return {}
