"""Map ENA24-detection onto the project's 15 classes and write an index.

Usage: python build_ena24_index.py ENA24_JSON CLASSES_JSON OUT_DIR [--images DIR]

Writes OUT_DIR/ena24_index.csv (one row per kept image) and
OUT_DIR/ena24_dropped.csv (images left out, with the reason).
Boxes are normalised to [0, 1] (x, y, w, h), like MegaDetector output, so the
pretrained crop pipeline can use them in place of detections.
"""
import argparse, collections, csv, json
from pathlib import Path

LABEL_MAP = {  # ENA24 category -> project class (configs/classes.json)
    "White_Tailed_Deer": "DEER",
    "Eastern Chipmunk": "SQUIRRELSANDCHIPMUNKS",
    "Eastern Gray Squirrel": "SQUIRRELSANDCHIPMUNKS",
    "Eastern Fox Squirrel": "SQUIRRELSANDCHIPMUNKS",
    "Northern Raccoon": "RACCOON",
    "Wild Turkey": "TURKEY",
    "Eastern Cottontail": "COTTONTAIL",
    "Coyote": "COYOTE",
    "American Black Bear": "BEAR",
    "Red Fox": "FOXRED",
    "Virginia Opossum": "OPOSSUM",
    "Grey Fox": "FOXGRAY",
    "Bobcat": "BOBCAT",
}

p = argparse.ArgumentParser()
p.add_argument("ena24_json"); p.add_argument("classes_json"); p.add_argument("out_dir")
p.add_argument("--images", default=None, help="extracted image folder, to check files exist")
a = p.parse_args()

d = json.load(open(a.ena24_json))
classes = json.load(open(a.classes_json))["classes"]
cats = {c["id"]: c["name"] for c in d["categories"]}
anns = collections.defaultdict(list)
for x in d["annotations"]:
    anns[x["image_id"]].append(x)
on_disk = None
if a.images:
    on_disk = {f.name for f in Path(a.images).rglob("*.jpg")}

kept, dropped = [], []
for im in d["images"]:
    names = {cats[x["category_id"]] for x in anns[im["id"]]}
    mapped = {LABEL_MAP[n] for n in names if n in LABEL_MAP}
    unmapped = sorted(n for n in names if n not in LABEL_MAP)
    reason = None
    if on_disk is not None and im["file_name"] not in on_disk:
        reason = "not in zip (" + ",".join(sorted(names)) + ")"
    elif not mapped:
        reason = "no project class: " + ",".join(unmapped)
    elif len(mapped) > 1 or unmapped:
        reason = "mixed labels: " + ",".join(sorted(names))
    if reason:
        dropped.append({"file_name": im["file_name"], "reason": reason}); continue
    label = mapped.pop()
    boxes = [x["bbox"] for x in anns[im["id"]]]
    bx = max(boxes, key=lambda b: b[2] * b[3])
    W, H = im["width"], im["height"]
    kept.append({"image_id": f"ena24_{Path(im['file_name']).stem}", "file": im["file_name"],
                 "label": label, "class_idx": classes.index(label),
                 "source_label": ",".join(sorted(names)), "width": W, "height": H,
                 "x": round(bx[0] / W, 5), "y": round(bx[1] / H, 5),
                 "w": round(bx[2] / W, 5), "h": round(bx[3] / H, 5), "n_boxes": len(boxes),
                 "group_id": f"ena24_{Path(im['file_name']).stem}"})

out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
for name, rows in (("ena24_index.csv", kept), ("ena24_dropped.csv", dropped)):
    with open(out / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"kept {len(kept):,}, dropped {len(dropped):,}")
print(collections.Counter(r["label"] for r in kept).most_common())
print(collections.Counter(r["reason"].split(":")[0].split(" (")[0] for r in dropped).most_common())
