"""Write a submission JSON smaller than 1 MB beside the input file."""

import argparse
import copy
import json
from pathlib import Path


MAX_BYTES = 1_000_000
DECIMAL_PLACES = 6


def round_floats(value):
    if isinstance(value, float):
        return round(value, DECIMAL_PLACES)
    if isinstance(value, list):
        return [round_floats(item) for item in value]
    if isinstance(value, dict):
        return {key: round_floats(item) for key, item in value.items()}
    return value


def compact_bytes(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def simplify_regions(document: dict, epsilon: float) -> dict:
    """Shorten segmentation contours while keeping valid polygon structure."""
    import cv2
    import numpy as np

    result = copy.deepcopy(document)

    def simplify(points: list[list[int]]) -> list[list[int]]:
        contour = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
        shortened = cv2.approxPolyDP(contour, epsilon, closed=True).reshape(-1, 2)
        return shortened.tolist() if len(shortened) >= 3 else points

    for record in result.get("segmentation", []):
        for region in record.get("regions", []):
            region["points"] = simplify(region["points"])
            if "holes" in region:
                region["holes"] = [simplify(hole) for hole in region["holes"]]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file", type=Path, help="JSON file to compress")
    args = parser.parse_args()

    source = args.json_file
    if source.suffix.lower() != ".json":
        parser.error("input file must have a .json extension")

    destination = source.with_name(f"{source.stem}_compressed.json")
    with source.open("r", encoding="utf-8") as file:
        data = round_floats(json.load(file))

    payload = compact_bytes(data)
    if len(payload) >= MAX_BYTES and isinstance(data, dict) and "segmentation" in data:
        for epsilon in (0.6, 0.62, 0.65, 0.75, 1.0, 1.5, 2.0):
            candidate = compact_bytes(simplify_regions(data, epsilon))
            if len(candidate) < MAX_BYTES:
                payload = candidate
                print(f"Simplified segmentation polygons with epsilon={epsilon:g} pixels")
                break

    if len(payload) >= MAX_BYTES:
        raise ValueError(f"Could not reduce {source} below 1 MB without more data loss")

    destination.write_bytes(payload)

    size = destination.stat().st_size
    print(f"Saved {destination} ({size:,} bytes; {size / 1_000_000:.2f} MB)")


if __name__ == "__main__":
    main()
