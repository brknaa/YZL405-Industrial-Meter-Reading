import os
import shutil
import torch
from ultralytics import YOLO

DATA_YAML = "data/processed/data.yaml"
MODEL_SAVE_DIR = "models"
PROJECT_DIR = "runs/pose"
RUN_NAME = "gauge_pose_yolov8n_cpu"


def train_model(epochs: int = 15, img_size: int = 320, batch_size: int = 8):
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Eğitim cihazı: {'GPU (CUDA)' if device == 0 else 'CPU (Optimize Mod)'}")

    # En hafif edge-ready YOLOv8n-Pose modeli
    model = YOLO("yolov8n-pose.pt")

    results = model.train(
        data=DATA_YAML,
        epochs=epochs,
        imgsz=img_size,       # 640 yerine 320: CPU'da eğitimi ~4 kat hızlandırır
        batch=batch_size,     # RAM'i yormadan dengeli batch boyutu
        device=device,
        project=PROJECT_DIR,
        name=RUN_NAME,
        seed=42,
        patience=5,           # 5 epoch iyileşme olmazsa erken durdurur
        cache=True,           # Görselleri RAM'e alarak disk okuma süresini sıfırlar
        workers=2,            # Windows CPU'da işlemci darboğazını önler
        degrees=10.0,
        fliplr=0.0,           # Yatay çevirme kapalı (min-max noktaları bozulmasın)
        verbose=True,
    )

    # En iyi ağırlık dosyasını models/best.pt olarak kaydet
    best_weight_src = os.path.join(PROJECT_DIR, RUN_NAME, "weights", "best.pt")
    if os.path.exists(best_weight_src):
        os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
        best_weight_dst = os.path.join(MODEL_SAVE_DIR, "best.pt")
        shutil.copy2(best_weight_src, best_weight_dst)
        print(f"\nEn iyi model başarıyla kaydedildi: {best_weight_dst}")

    # Test seti üzerinde performans değerlendirmesi
    print("\n--- Test Seti Değerlendirmesi Başlıyor ---")
    best_model = YOLO(os.path.join(MODEL_SAVE_DIR, "best.pt"))
    metrics = best_model.val(data=DATA_YAML, split="test", imgsz=img_size, device=device)

    print(f"Test Box mAP50      : {metrics.box.map50:.4f}")
    print(f"Test Box mAP50-95   : {metrics.box.map:.4f}")
    print(f"Test Pose mAP50     : {metrics.pose.map50:.4f}")
    print(f"Test Pose mAP50-95  : {metrics.pose.map:.4f}")


if __name__ == "__main__":
    train_model(epochs=15, img_size=320, batch_size=8)