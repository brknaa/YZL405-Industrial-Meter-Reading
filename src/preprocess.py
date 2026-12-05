import json
import os
import shutil
import cv2
import yaml
from sklearn.model_selection import train_test_split


def find_dataset_dir(search_root: str = "data") -> str:
    """'train__kpts_coco.json' dosyasını içeren veri seti klasörünü otomatik bulur."""
    for root, _, files in os.walk(search_root):
        if "train__kpts_coco.json" in files:
            return root
    raise FileNotFoundError(
        "'train__kpts_coco.json' bulunamadı! Lütfen 'sample_synth_datasets' klasörünü "
        "'YZL405_Gosterge_Sistem/data/raw/' içine kopyaladığınızdan emin olun."
    )


BASE_RAW_DIR = find_dataset_dir("data")
print(f"Veri seti klasörü bulundu: {BASE_RAW_DIR}")

IMG_ROOT_DIR = os.path.join(BASE_RAW_DIR, "data")
TRAIN_JSON = os.path.join(BASE_RAW_DIR, "train__kpts_coco.json")
VAL_JSON = os.path.join(BASE_RAW_DIR, "val__kpts_coco.json")

OUT_DIR = "data/processed"
SEED = 42


def resolve_image_path(file_name: str, img_root: str) -> str | None:
    """COCO JSON içindeki file_name yolunu diskte bulur."""
    direct_path = os.path.join(img_root, file_name)
    if os.path.exists(direct_path):
        return direct_path

    base_only = os.path.join(img_root, os.path.basename(file_name))
    if os.path.exists(base_only):
        return base_only

    target = os.path.basename(file_name)
    for root, _, files in os.walk(img_root):
        if target in files:
            return os.path.join(root, target)
    return None


def parse_coco_keypoints(json_path: str) -> list[dict]:
    """COCO Keypoint JSON dosyasını okuyup YOLOv8-Pose formatına çevirir."""
    with open(json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # Keypoint sırasını JSON metadata'dan dinamik olarak al (dial_max, dial_min, dial_center, dial_tip)
    kpt_meta = coco.get("info", {}).get("keypoints_metadata", [])
    kpt_names = [item["name"] for item in sorted(kpt_meta, key=lambda x: x["id"])]
    num_kpts = len(kpt_names) if kpt_names else 4
    print(f"[{os.path.basename(json_path)}] Tespit edilen keypoint sırası: {kpt_names}")

    images_map = {img["id"]: img for img in coco.get("images", [])}
    anns_by_img = {}
    for ann in coco.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    records = []
    for img_id, img_info in images_map.items():
        anns = anns_by_img.get(img_id, [])
        if not anns:
            continue

        img_path = resolve_image_path(img_info["file_name"], IMG_ROOT_DIR)
        if img_path is None:
            continue

        w = float(img_info.get("width", 0))
        h = float(img_info.get("height", 0))
        if w <= 0 or h <= 0:
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]

        yolo_lines = []
        for ann in anns:
            bbox = ann.get("bbox", [])
            kpts = ann.get("keypoints", [])
            if len(bbox) != 4 or len(kpts) < num_kpts * 3:
                continue

            # COCO bbox: [x_min, y_min, box_w, box_h] -> YOLO: [xc, yc, bw, bh]
            x_min, y_min, box_w, box_h = bbox
            xc = min(max((x_min + box_w / 2.0) / w, 0.0), 1.0)
            yc = min(max((y_min + box_h / 2.0) / h, 0.0), 1.0)
            bw = min(max(box_w / w, 0.0), 1.0)
            bh = min(max(box_h / h, 0.0), 1.0)

            # Keypoint normalizasyonu: [x1, y1, v1, x2, y2, v2, ...]
            kp_parts = []
            for i in range(num_kpts):
                kx = kpts[i * 3]
                ky = kpts[i * 3 + 1]
                kv = int(kpts[i * 3 + 2])
                if kv > 0:
                    nx = min(max(kx / w, 0.0), 1.0)
                    ny = min(max(ky / h, 0.0), 1.0)
                    kp_parts.append(f"{nx:.6f} {ny:.6f} 2")
                else:
                    kp_parts.append("0.000000 0.000000 0")

            line = f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} " + " ".join(kp_parts)
            yolo_lines.append(line)

        if yolo_lines:
            records.append({
                "img_path": img_path,
                "yolo_lines": yolo_lines,
                "kpt_names": kpt_names,
            })

    return records


def save_split(records: list[dict], split_name: str):
    """Görüntüleri ve YOLO etiket dosyalarını hedef klasöre kopyalar."""
    img_out = os.path.join(OUT_DIR, split_name, "images")
    lbl_out = os.path.join(OUT_DIR, split_name, "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    for idx, rec in enumerate(records):
        ext = os.path.splitext(rec["img_path"])[1]
        unique_name = f"{split_name}_{idx:05d}{ext}"
        stem = os.path.splitext(unique_name)[0]

        shutil.copy2(rec["img_path"], os.path.join(img_out, unique_name))
        with open(os.path.join(lbl_out, f"{stem}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(rec["yolo_lines"]) + "\n")


def main():
    train_records = parse_coco_keypoints(TRAIN_JSON)
    val_all_records = parse_coco_keypoints(VAL_JSON)

    if not train_records or not val_all_records:
        raise RuntimeError("Kayıtlar okunamadı! Klasör yollarını kontrol edin.")

    # Orijinal val setini %50 Validation, %50 Test olarak sızıntısız ayır
    val_records, test_records = train_test_split(
        val_all_records, test_size=0.50, random_state=SEED
    )

    save_split(train_records, "train")
    save_split(val_records, "val")
    save_split(test_records, "test")

    kpt_names = train_records[0]["kpt_names"] or ["dial_max", "dial_min", "dial_center", "dial_tip"]

    yaml_cfg = {
        "path": os.path.abspath(OUT_DIR),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "kpt_shape": [len(kpt_names), 3],
        "keypoint_names": kpt_names,
        "names": {0: "analog_gauge"},
    }
    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(yaml_cfg, f, sort_keys=False)

    print("\n--- Ön İşleme Başarıyla Tamamlandı ---")
    print(f"Train örnek sayısı : {len(train_records)}")
    print(f"Val örnek sayısı   : {len(val_records)}")
    print(f"Test örnek sayısı  : {len(test_records)}")
    print(f"Oluşturulan config : {os.path.join(OUT_DIR, 'data.yaml')}")


if __name__ == "__main__":