import argparse
import gzip
import io
import json
import mimetypes
import os
import re
import signal
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, parse_qs
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

LARS_CATEGORIES = [
	{"id": 1, "name": "Static Obstacle", "supercategory": "obstacle", "isthing": 0, "color": [255, 212, 25]},
	{"id": 3, "name": "Water", "supercategory": "water", "isthing": 0, "color": [70, 245, 255]},
	{"id": 5, "name": "Sky", "supercategory": "sky", "isthing": 0, "color": [170, 0, 255]},
	{"id": 11, "name": "Boat/ship", "supercategory": "obstacle", "isthing": 1, "color": [255, 39, 43]},
	{"id": 12, "name": "Row boats", "supercategory": "obstacle", "isthing": 1, "color": [255, 39, 43]},
	{"id": 13, "name": "Paddle board", "supercategory": "obstacle", "isthing": 1, "color": [255, 39, 43]},
	{"id": 14, "name": "Buoy", "supercategory": "obstacle", "isthing": 1, "color": [255, 39, 43]},
	{"id": 15, "name": "Swimmer", "supercategory": "obstacle", "isthing": 1, "color": [255, 39, 43]},
	{"id": 16, "name": "Animal", "supercategory": "obstacle", "isthing": 1, "color": [255, 39, 43]},
	{"id": 17, "name": "Float", "supercategory": "obstacle", "isthing": 1, "color": [255, 39, 43]},
	{"id": 19, "name": "Other", "supercategory": "obstacle", "isthing": 1, "color": [255, 39, 43]},
	{"id": 2, "name": "Unknown", "supercategory": "unknown", "isthing": 0, "color": [128, 128, 128]},
]

UNKNOWN = LARS_CATEGORIES[-1]
SEMANTIC_VALUES = {"obstacle": 0, "water": 1, "sky": 2, "unknown": 255}
IGNORE_SEMANTIC = 255
TRASH = "_deleted"

ROOT = None
SAM_URL = None
CLASS_CACHE = {}
ANNOTATIONS = {}
DIRTY = set()
LOCK = threading.Lock()


def find_splits(root):
	splits = []

	if (root / "images").is_dir():
		splits.append(".")

	for child in sorted(root.iterdir()):
		if child.is_dir() and child.name != TRASH and (child / "images").is_dir():
			splits.append(child.name)

	return splits


def split_dir(split):
	if split not in find_splits(ROOT):
		raise ValueError(f"unknown split: {split}")

	return ROOT / split


def natural_key(name):
	return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def list_images(sdir):
	return sorted((p.name for p in (sdir / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS), key=natural_key)


def image_path(sdir, name):
	if name not in list_images(sdir):
		raise ValueError(f"unknown image: {name}")

	return sdir / "images" / name


def mask_name(name):
	return Path(name).stem + ".png"


def trash_dir(sdir):
	return ROOT / TRASH / sdir.relative_to(ROOT)


def image_files(sdir, name):
	return [sdir / "images" / name, sdir / "panoptic_masks" / mask_name(name), sdir / "semantic_masks" / mask_name(name)]


def write_atomic(path, data):
	tmp = path.with_name(path.name + ".tmp")
	tmp.write_bytes(data)
	os.replace(tmp, path)


def write_png(path, array, mode):
	buffer = io.BytesIO()
	Image.fromarray(array, mode).save(buffer, "PNG", compress_level=1)
	write_atomic(path, buffer.getvalue())


def load_annotations(sdir):
	if sdir not in ANNOTATIONS:
		path = sdir / "panoptic_annotations.json"
		ANNOTATIONS[sdir] = json.loads(path.read_bytes()) if path.exists() else {"info": {}, "images": [], "annotations": [], "categories": list(LARS_CATEGORIES), "licenses": []}
		categories = ANNOTATIONS[sdir]["categories"]
		taken = next((c for c in categories if c["id"] == UNKNOWN["id"]), None)

		if taken is None:
			categories.append(dict(UNKNOWN))
			DIRTY.add(sdir)
		elif taken["name"] != UNKNOWN["name"]:
			raise SystemExit(f"{path}: category id {UNKNOWN['id']} is used by {taken['name']}, cannot add {UNKNOWN['name']}")

	return ANNOTATIONS[sdir]


def save_annotations(sdir, data):
	ANNOTATIONS[sdir] = data
	DIRTY.add(sdir)


def flush_annotations():
	for sdir in sorted(DIRTY):
		start = time.perf_counter()
		sdir.mkdir(parents=True, exist_ok=True)
		write_atomic(sdir / "panoptic_annotations.json", json.dumps(ANNOTATIONS[sdir]).encode())
		DIRTY.discard(sdir)
		print(f"{sdir.relative_to(ROOT)}/panoptic_annotations.json written in {time.perf_counter() - start:.2f} s")


def flush_loop(interval):
	while True:
		time.sleep(interval)

		with LOCK:
			try:
				flush_annotations()
			except OSError as e:
				print(f"writing annotations failed, will retry: {e}")


def find_annotation(data, name):
	target = mask_name(name)

	for ann in data["annotations"]:
		if ann["file_name"] == target:
			return ann

	return None


def read_ids(sdir, name):
	path = sdir / "panoptic_masks" / mask_name(name)

	if not path.exists():
		width, height = Image.open(image_path(sdir, name)).size
		return np.zeros((height, width), dtype=np.uint32)

	rgb = np.array(Image.open(path).convert("RGB")).astype(np.uint32)
	return rgb[..., 0] + (rgb[..., 1] << 8) + (rgb[..., 2] << 16)


def segment_list(data, name, ids):
	cat_ids = {c["id"] for c in data["categories"]}
	ann = find_annotation(data, name)
	known = {s["id"]: s for s in ann["segments_info"]} if ann else {}
	segments = []

	for sid in np.unique(ids).tolist():
		if sid == 0:
			continue

		if sid in known:
			segments.append({"id": sid, "category_id": known[sid]["category_id"], "iscrowd": known[sid].get("iscrowd", 0)})
		else:
			category = sid & 0xFFFF if (sid & 0xFFFF) in cat_ids else 19
			segments.append({"id": sid, "category_id": category, "iscrowd": 0})

	return segments


def load_meta(sdir, name):
	data = load_annotations(sdir)
	ids = read_ids(sdir, name)
	height, width = ids.shape
	return {"width": width, "height": height, "categories": data["categories"], "segments": segment_list(data, name, ids)}, ids


def mask_classes(path):
	mtime = path.stat().st_mtime
	cached = CLASS_CACHE.get(path)

	if cached and cached[0] == mtime:
		return cached[1]

	rgb = np.array(Image.open(path).convert("RGB")).astype(np.uint32)
	classes = np.nonzero(np.bincount((rgb[..., 0] + (rgb[..., 1] << 8)).ravel()))[0].tolist()
	CLASS_CACHE[path] = (mtime, classes)
	return classes


def class_key(category_id, iscrowd):
	return f"{category_id}c" if iscrowd else str(category_id)


def image_classes(sdir):
	data = load_annotations(sdir)
	cat_ids = {c["id"] for c in data["categories"]}
	sizes = {img["id"]: img["width"] * img["height"] for img in data["images"]}
	known = {}

	for ann in data["annotations"]:
		keys = {class_key(s["category_id"], s.get("iscrowd", 0)) for s in ann["segments_info"]}

		if sum(s["area"] for s in ann["segments_info"]) < sizes.get(ann["image_id"], 0):
			keys.add("0")

		known[ann["file_name"]] = sorted(keys)

	result = {}

	for name in list_images(sdir):
		path = sdir / "panoptic_masks" / mask_name(name)

		if mask_name(name) in known:
			result[name] = known[mask_name(name)]
		elif path.exists():
			result[name] = sorted({class_key(c if c in cat_ids or c == 0 else 19, 0) for c in mask_classes(path)})
		else:
			result[name] = []

	return {"categories": data["categories"], "images": result}


def derive(ids, segment_map, categories):
	height, width = ids.shape
	unique, inverse = np.unique(ids, return_inverse=True)
	inverse = inverse.reshape(ids.shape)
	areas = np.bincount(inverse.ravel(), minlength=len(unique))
	rows = np.zeros((len(unique), height), dtype=bool)
	cols = np.zeros((len(unique), width), dtype=bool)
	rows[inverse, np.arange(height)[:, None]] = True
	cols[inverse, np.arange(width)] = True
	y0, y1 = rows.argmax(1), height - rows[:, ::-1].argmax(1)
	x0, x1 = cols.argmax(1), width - cols[:, ::-1].argmax(1)
	semantic_lut = np.full(len(unique), IGNORE_SEMANTIC, dtype=np.uint8)
	segments_info = []

	for index, sid in enumerate(unique.tolist()):
		if sid == 0:
			continue

		segment = segment_map[sid]
		category = categories[segment["category_id"]]
		semantic_lut[index] = SEMANTIC_VALUES[category["supercategory"]]

		bbox = [int(x0[index]), int(y0[index]), int(x1[index] - x0[index]), int(y1[index] - y0[index])]
		segments_info.append({"id": sid, "category_id": segment["category_id"], "area": int(areas[index]), "bbox": bbox, "iscrowd": int(segment["iscrowd"])})

	return semantic_lut[inverse], segments_info


def add_entry(data, name, ids, segments_info):
	height, width = ids.shape
	image = next((img for img in data["images"] if img["file_name"] == name), None)

	if image is None:
		image = {"id": max((img["id"] for img in data["images"]), default=0) + 1, "width": width, "height": height, "file_name": name}
		data["images"].append(image)

	data["annotations"].append({"image_id": image["id"], "file_name": mask_name(name), "segments_info": segments_info})


def save_image(sdir, name, ids, segment_map):
	data = load_annotations(sdir)
	categories = {c["id"]: c for c in data["categories"]}
	semantic, segments_info = derive(ids, segment_map, categories)

	rgb = np.stack([ids & 255, (ids >> 8) & 255, (ids >> 16) & 255], axis=-1).astype(np.uint8)
	(sdir / "panoptic_masks").mkdir(exist_ok=True)
	(sdir / "semantic_masks").mkdir(exist_ok=True)
	write_png(sdir / "panoptic_masks" / mask_name(name), rgb, "RGB")
	write_png(sdir / "semantic_masks" / mask_name(name), semantic, "L")

	ann = find_annotation(data, name)

	if ann is None:
		add_entry(data, name, ids, segments_info)
	else:
		ann["segments_info"] = segments_info

	save_annotations(sdir, data)

	list_path = sdir / "image_list.txt"
	stems = list_path.read_text().split() if list_path.exists() else []

	if Path(name).stem not in stems:
		write_atomic(list_path, "".join(stem + "\n" for stem in stems + [Path(name).stem]).encode())


def read_saved(sdir):
	path = sdir / "saved_images.txt"
	return set(path.read_text().splitlines()) if path.exists() else set()


def set_saved(sdir, name, saved):
	stems = read_saved(sdir) - {Path(name).stem}

	if saved:
		stems.add(Path(name).stem)

	write_atomic(sdir / "saved_images.txt", "".join(stem + "\n" for stem in sorted(stems, key=natural_key)).encode())


def write_image_list(sdir):
	write_atomic(sdir / "image_list.txt", "".join(Path(name).stem + "\n" for name in list_images(sdir)).encode())


def rename_image(sdir, name, stem):
	image_path(sdir, name)

	if not re.fullmatch(r"[\w-][\w.-]*", stem):
		raise ValueError(f"invalid name: {stem}")

	if any(Path(n).stem == stem for n in list_images(sdir)):
		raise ValueError(f"name already taken: {stem}")

	new = stem + Path(name).suffix
	moves = [(src, dst) for src, dst in zip(image_files(sdir, name), image_files(sdir, new)) if src.exists()]

	if any(dst.exists() for _, dst in moves):
		raise ValueError(f"files for {stem} already exist")

	for src, dst in moves:
		src.rename(dst)

	data = load_annotations(sdir)

	for image in data["images"]:
		if image["file_name"] == name:
			image["file_name"] = new

	for ann in data["annotations"]:
		if ann["file_name"] == mask_name(name):
			ann["file_name"] = mask_name(new)

	save_annotations(sdir, data)
	write_image_list(sdir)
	set_saved(sdir, name, False)


def delete_image(sdir, name):
	image_path(sdir, name)
	data = load_annotations(sdir)
	image = next((img for img in data["images"] if img["file_name"] == name), None)
	ann = find_annotation(data, name)
	data["images"] = [img for img in data["images"] if img is not image]
	data["annotations"] = [a for a in data["annotations"] if a is not ann]

	tdir = trash_dir(sdir)
	trash = load_annotations(tdir)
	trash["categories"] = data["categories"]
	trash["images"] = [img for img in trash["images"] if img["file_name"] != name] + ([image] if image else [])
	trash["annotations"] = [a for a in trash["annotations"] if a["file_name"] != mask_name(name)] + ([ann] if ann else [])

	for src in image_files(sdir, name):
		if src.exists():
			(tdir / src.parent.name).mkdir(parents=True, exist_ok=True)
			os.replace(src, tdir / src.parent.name / src.name)

	save_annotations(tdir, trash)
	save_annotations(sdir, data)
	write_image_list(sdir)
	set_saved(sdir, name, False)


def sync_split(sdir):
	names = list_images(sdir)
	write_image_list(sdir)

	data = load_annotations(sdir)
	trash = load_annotations(trash_dir(sdir))
	categories = {c["id"]: c for c in data["categories"]}
	annotated = {ann["file_name"] for ann in data["annotations"]}
	(sdir / "semantic_masks").mkdir(exist_ok=True)
	added = 0

	for name in names:
		semantic_path = sdir / "semantic_masks" / mask_name(name)
		has_entry = mask_name(name) in annotated

		if not (sdir / "panoptic_masks" / mask_name(name)).exists() or (has_entry and semantic_path.exists()):
			continue

		ids = read_ids(sdir, name)
		source = trash if find_annotation(trash, name) else data
		segment_map = {s["id"]: s for s in segment_list(source, name, ids)}
		semantic, segments_info = derive(ids, segment_map, categories)

		if not semantic_path.exists():
			write_png(semantic_path, semantic, "L")
			print(f"{sdir.name}/{name}: semantic mask written")

		if not has_entry:
			add_entry(data, name, ids, segments_info)
			print(f"{sdir.name}/{name}: annotation entry added")
			added += 1

	if added:
		save_annotations(sdir, data)


class Handler(BaseHTTPRequestHandler):
	timeout = 60

	def log_message(self, format, *args):
		pass

	def handle(self):
		try:
			super().handle()
		except (BrokenPipeError, ConnectionResetError, TimeoutError):
			pass

	def send(self, status, body, content_type="application/json"):
		if isinstance(body, (dict, list)):
			body = json.dumps(body).encode()

		gzipped = len(body) > 4096 and not content_type.startswith("image/") and "gzip" in self.headers.get("Accept-Encoding", "")

		if gzipped:
			body = gzip.compress(body, 6)

		self.send_response(status)
		self.send_header("Content-Type", content_type)
		self.send_header("Content-Length", str(len(body)))
		self.send_header("Cache-Control", "no-store")

		if gzipped:
			self.send_header("Content-Encoding", "gzip")

		self.end_headers()
		self.wfile.write(body)

	def params(self):
		query = parse_qs(urlparse(self.path).query)
		return {key: values[0] for key, values in query.items()}

	def do_GET(self):
		with LOCK:
			response = self.get(urlparse(self.path).path, self.params())

		self.send(*response)

	def do_POST(self):
		route = urlparse(self.path).path
		p = self.params()
		body = self.rfile.read(int(self.headers.get("Content-Length", 0)))

		if self.headers.get("Content-Encoding") == "gzip":
			body = gzip.decompress(body)

		if route == "/api/sam":
			response = self.sam(p)
		else:
			with LOCK:
				response = self.post(route, p, body)

		self.send(*response)

	def get(self, route, p):
		try:
			if route == "/":
				return 200, (Path(__file__).parent / "index.html").read_bytes(), "text/html; charset=utf-8"

			if route == "/api/splits":
				return 200, {"root": str(ROOT), "splits": find_splits(ROOT)}

			if route == "/api/images":
				sdir = split_dir(p["split"])
				masks = sdir / "panoptic_masks"
				done = {f.name for f in masks.iterdir()} if masks.is_dir() else set()
				saved = read_saved(sdir)
				return 200, [{"name": n, "labeled": mask_name(n) in done, "saved": Path(n).stem in saved} for n in list_images(sdir)]

			if route == "/api/classes":
				return 200, image_classes(split_dir(p["split"]))

			if route == "/api/image":
				path = image_path(split_dir(p["split"]), p["name"])
				return 200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream"

			if route == "/api/meta":
				meta, _ = load_meta(split_dir(p["split"]), p["name"])
				return 200, meta

			if route == "/api/ids":
				sdir = split_dir(p["split"])
				image_path(sdir, p["name"])
				return 200, read_ids(sdir, p["name"]).astype("<u4").tobytes(), "application/octet-stream"

			return 404, {"error": "not found"}
		except (ValueError, KeyError, OSError) as e:
			return 400, {"error": str(e)}

	def sam(self, p):
		try:
			path = image_path(split_dir(p["split"]), p["name"])

			with urlopen(Request(f"{SAM_URL}/segment?{urlparse(self.path).query}", data=path.read_bytes()), timeout=120) as response:
				return 200, response.read(), "application/octet-stream"
		except HTTPError as e:
			return e.code, e.read()
		except URLError as e:
			return 502, {"error": f"cannot reach SAM server at {SAM_URL}: {e.reason}"}
		except (ValueError, KeyError) as e:
			return 400, {"error": str(e)}

	def post(self, route, p, body):
		try:
			if route == "/api/rename":
				rename_image(split_dir(p["split"]), p["name"], p["to"])
				return 200, {"ok": True}

			if route == "/api/delete":
				delete_image(split_dir(p["split"]), p["name"])
				return 200, {"ok": True}

			if route != "/api/save":
				return 404, {"error": "not found"}

			sdir = split_dir(p["split"])
			image_path(sdir, p["name"])
			meta_length = struct.unpack("<I", body[:4])[0]
			meta = json.loads(body[4:4 + meta_length])
			ids = np.frombuffer(body[4 + meta_length:], dtype="<u4").reshape(meta["height"], meta["width"])
			segment_map = {s["id"]: s for s in meta["segments"]}

			missing = set(np.unique(ids).tolist()) - set(segment_map) - {0}

			if missing:
				raise ValueError(f"segments without category: {sorted(missing)}")

			save_image(sdir, p["name"], ids, segment_map)
			set_saved(sdir, p["name"], True)
			return 200, {"ok": True}
		except (ValueError, KeyError, OSError) as e:
			return 400, {"error": str(e)}


def default_root():
	found = sorted((p for p in Path(__file__).parent.glob("LaRS_*") if p.is_dir()), key=lambda p: natural_key(p.name))

	if not found:
		raise SystemExit("no LaRS_* folder found next to server.py, pass the dataset folder as an argument")

	return found[0]


def main():
	global ROOT, SAM_URL
	parser = argparse.ArgumentParser()
	parser.add_argument("root", nargs="?")
	parser.add_argument("--port", type=int, default=8000)
	parser.add_argument("--sam", default="http://127.0.0.1:8001")
	parser.add_argument("--flush", type=float, default=15, help="seconds between writes of panoptic_annotations.json")
	args = parser.parse_args()

	ROOT = Path(args.root or default_root()).resolve()
	SAM_URL = args.sam

	if not find_splits(ROOT):
		raise SystemExit(f"no folder with an images/ subfolder found in {ROOT}")

	for split in find_splits(ROOT):
		sync_split(ROOT / split)

	flush_annotations()

	for sig in (signal.SIGTERM, signal.SIGHUP):
		signal.signal(sig, lambda *args: sys.exit(0))

	threading.Thread(target=flush_loop, args=(args.flush,), daemon=True).start()
	httpd = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
	print(f"http://localhost:{args.port}")

	try:
		httpd.serve_forever()
	except KeyboardInterrupt:
		pass
	finally:
		with LOCK:
			flush_annotations()


if __name__ == "__main__":
	main()