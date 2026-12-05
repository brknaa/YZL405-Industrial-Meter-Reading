import os
import shutil
from ultralytics import YOLO

DATA_YAML = "data/processed/data.yaml"
MODEL_SAVE_DIR = "models"


def find_latest_best_pt(search_root: str = "runs") -> str:
    """Eğitim sonucunda oluşan en güncel best.pt dosyasını otomatik bulur."""
    candidates = []
    for root, _, files in os.walk(search_root):
        if "best.pt" in files:
            full_path = os.path.join(root, "best.pt")
            candidates.append((os.path.getmtime(full_path), full_path))

    if not candidates:
        raise FileNotFoundError("'runs' klasörü altında best.pt bulunamadı!")

    candidates.sort(reverse=True)
    return candidates[0][1]


def evaluate():
    best_pt_src = find_latest_best_pt("runs")
    print(f"Eğitilmiş model bulundu: {best_pt_src}")

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    best_pt_dst = os.path.join(MODEL_SAVE_DIR, "best.pt")
    shutil.copy2(best_pt_src, best_pt_dst)
    print(f"Model başarıyla kopyalandı: {best_pt_dst}")

    print("\n--- Test Seti Değerlendirmesi Başlıyor ---")
    model = YOLO(best_pt_dst)
    metrics = model.val(data=DATA_YAML, split="test", imgsz=320, device="cpu")

    print("\n=== TEST SETİ SONUÇLARI (RAPOR İÇİN KAYDET) ===")
    print(f"Test Box mAP50      : {metrics.box.map50:.4f}")
    print(f"Test Box mAP50-95   : {metrics.box.map:.4f}")
    print(f"Test Pose mAP50     : {metrics.pose.map50:.4f}")
    print(f"Test Pose mAP50-95  : {metrics.pose.map:.4f}")


if __name__ == "__main__":
    evaluate()