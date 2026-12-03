import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

VOID = 0
STATIC_OBSTACLE = 1
WATER = 3
SKY = 5
STUFF = [VOID, STATIC_OBSTACLE, WATER, SKY]
MIN_PIXELS = 10
BAND_WIDTH = 2
EIGHT_NEIGHBOURS = np.ones((3, 3), bool)


def load_ids(path):
	rgb = np.array(Image.open(path).convert("RGB")).astype(np.int64)
	return rgb[..., 0] + 256 * rgb[..., 1] + 65536 * rgb[..., 2]


def save_ids(ids, path):
	rgb = np.stack([ids % 256, ids // 256 % 256, ids // 65536], axis=-1).astype(np.uint8)
	Image.fromarray(rgb).save(path)


def remove_small_instances(ids):
	segment_ids, counts = np.unique(ids, return_counts=True)
	small = [i for i, c in zip(segment_ids, counts) if c < MIN_PIXELS and i not in STUFF]
	ids[np.isin(ids, small)] = VOID


def fill_enclosed_holes(ids):
	labels, _ = ndimage.label(ids == VOID, structure=EIGHT_NEIGHBOURS)

	for label, box in enumerate(ndimage.find_objects(labels), start=1):
		rows, cols = box
		rows = slice(max(rows.start - 1, 0), rows.stop + 1)
		cols = slice(max(cols.start - 1, 0), cols.stop + 1)
		hole = labels[rows, cols] == label

		if hole.sum() >= MIN_PIXELS:
			continue

		border = ndimage.binary_dilation(hole, EIGHT_NEIGHBOURS) & ~hole
		neighbours = np.unique(ids[rows, cols][border])

		if len(neighbours) == 1:
			ids[rows, cols][hole] = neighbours[0]


def fill_bands(ids):
	for segment_id in (SKY, WATER):
		grown = ndimage.binary_dilation(ids == segment_id, EIGHT_NEIGHBOURS, iterations=BAND_WIDTH)
		ids[grown & (ids == VOID)] = segment_id


def grow_instances(ids):
	instances = np.where(np.isin(ids, STUFF), VOID, ids)
	grown = ndimage.maximum_filter(instances, footprint=EIGHT_NEIGHBOURS)
	void = ids == VOID
	ids[void] = grown[void]


def describe_segments(ids, categories):
	segment_ids, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
	boxes = ndimage.find_objects(inverse.reshape(ids.shape) + 1)
	segments = []

	for segment_id, count, (rows, cols) in zip(segment_ids, counts, boxes):
		if segment_id == VOID:
			continue

		bbox = [cols.start, rows.start, cols.stop - cols.start, rows.stop - rows.start]
		segments.append({"id": int(segment_id), "category_id": categories[segment_id], "area": int(count), "bbox": bbox, "iscrowd": 0})

	return segments


def clean(path):
	ids = load_ids(path)
	void_before = (ids == VOID).sum()

	remove_small_instances(ids)
	fill_enclosed_holes(ids)
	fill_bands(ids)
	grow_instances(ids)

	save_ids(ids, path)
	print(f"{path.name}: void {void_before} -> {(ids == VOID).sum()}")
	return ids


def main():
	directory = Path(sys.argv[1])
	annotations_path = Path(sys.argv[2])
	dataset = json.loads(annotations_path.read_text())

	for annotation in dataset["annotations"]:
		path = directory / annotation["file_name"]

		if not path.exists():
			continue

		categories = {segment["id"]: segment["category_id"] for segment in annotation["segments_info"]}
		ids = clean(path)
		annotation["segments_info"] = describe_segments(ids, categories)

	(directory / f"{annotations_path.stem}_cleaned.json").write_text(json.dumps(dataset))


if __name__ == "__main__":
	main()