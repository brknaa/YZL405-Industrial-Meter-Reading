import math
import os
import cv2
import numpy as np
from ultralytics import YOLO


def compute_clockwise_angle_deg(center: tuple[float, float], point: tuple[float, float]) -> float:
    """Merkez noktasına göre verilen noktanın saat yönündeki açısını [0, 360) derece olarak döner."""
    dx = point[0] - center[0]
    dy = point[1] - center[1]  # Görüntü koordinatlarında +y aşağı doğrudur (saat yönü pozitif)
    angle = math.degrees(math.atan2(dy, dx))
    return angle % 360.0


def calculate_gauge_reading(
    keypoints: np.ndarray,
    min_scale: float = 0.0,
    max_scale: float = 100.0,
) -> dict:
    """
    Keypoint sırası (data.yaml ile birebir aynı):
      0: dial_max
      1: dial_min
      2: dial_center
      3: dial_tip
    """
    p_max = (float(keypoints[0][0]), float(keypoints[0][1]))
    p_min = (float(keypoints[1][0]), float(keypoints[1][1]))
    p_center = (float(keypoints[2][0]), float(keypoints[2][1]))
    p_tip = (float(keypoints[3][0]), float(keypoints[3][1]))

    ang_max = compute_clockwise_angle_deg(p_center, p_max)
    ang_min = compute_clockwise_angle_deg(p_center, p_min)
    ang_tip = compute_clockwise_angle_deg(p_center, p_tip)

    # Saat yönünde min -> max toplam açısal yay
    total_sweep = (ang_max - ang_min) % 360.0
    if total_sweep < 10.0:
        total_sweep = 270.0  # Güvenlik varsayılanı

    # Saat yönünde min -> tip mevcut açısal yay
    current_sweep = (ang_tip - ang_min) % 360.0

    # İbre sıfırın biraz altına düştüyse (örn. 355 derece fark) 0'a sabitle
    if current_sweep > total_sweep:
        if (360.0 - current_sweep) < (current_sweep - total_sweep):
            current_sweep = 0.0
        else:
            current_sweep = total_sweep

    ratio = min(max(current_sweep / total_sweep, 0.0), 1.0)
    scaled_value = min_scale + ratio * (max_scale - min_scale)

    return {
        "ratio": round(ratio, 4),
        "value": round(scaled_value, 2),
        "points": {
            "max": p_max,
            "min": p_min,
            "center": p_center,
            "tip": p_tip,
        },
    }


def annotate_image(image: np.ndarray, bbox: list[float], reading_info: dict, unit: str = "bar") -> np.ndarray:
    """Tespit edilen kadranı, 4 anahtar noktayı ve okunan değeri görsel üzerine çizer."""
    vis = image.copy()
    x1, y1, x2, y2 = map(int, bbox)
    pts = reading_info["points"]

    # Kadran kutusu
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 2)

    # Merkez -> İbre ucu çizgisi
    c_pt = (int(pts["center"][0]), int(pts["center"][1]))
    t_pt = (int(pts["tip"][0]), int(pts["tip"][1]))
    min_pt = (int(pts["min"][0]), int(pts["min"][1]))
    max_pt = (int(pts["max"][0]), int(pts["max"][1]))

    cv2.line(vis, c_pt, t_pt, (0, 0, 255), 2)
    cv2.circle(vis, c_pt, 5, (255, 255, 0), -1)   # Merkez: Camgöbeği
    cv2.circle(vis, t_pt, 5, (0, 0, 255), -1)     # İbre ucu: Kırmızı
    cv2.circle(vis, min_pt, 5, (255, 0, 0), -1)   # Min: Mavi
    cv2.circle(vis, max_pt, 5, (0, 165, 255), -1) # Max: Turuncu

    label = f"Deger: {reading_info['value']} {unit} (%{reading_info['ratio']*100:.1f})"
    cv2.putText(vis, label, (x1, max(y1 - 10, 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return vis


def test_on_sample_images(num_samples: int = 5):
    """Test klasöründeki örnek görseller üzerinde okumayı test eder ve sonuçları kaydeder."""
    model = YOLO("models/best.pt")
    test_dir = "data/processed/test/images"
    out_dir = "runs/analog_predictions"
    os.makedirs(out_dir, exist_ok=True)

    sample_files = sorted(os.listdir(test_dir))[:num_samples]
    for fname in sample_files:
        img_path = os.path.join(test_dir, fname)
        img = cv2.imread(img_path)
        results = model.predict(img, imgsz=320, conf=0.5, verbose=False)[0]

        if results.keypoints is not None and len(results.keypoints.xy) > 0:
            bbox = results.boxes.xyxy[0].cpu().numpy().tolist()
            kpts = results.keypoints.xy[0].cpu().numpy()

            # Örnek ölçek: 0 - 6.0 bar (Endava sentetik kadran ölçeği)
            reading = calculate_gauge_reading(kpts, min_scale=0.0, max_scale=6.0)
            vis_img = annotate_image(img, bbox, reading, unit="bar")
            cv2.imwrite(os.path.join(out_dir, fname), vis_img)
            print(f"{fname} -> Okunan Değer: {reading['value']} bar (Oran: %{reading['ratio']*100:.1f})")


if __name__ == "__main__":
    test_on_sample_images(num_samples=5)