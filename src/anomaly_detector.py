import numpy as np


class IndustrialAnomalyDetector:
    """
    İki katmanlı endüstriyel anomali tespit motoru:
      1. Kural Tabanlı Eşik Analizi (Güvenli / Uyarı / Kritik Bölge)
      2. İstatistiksel Z-Score Analizi (Zaman serisi / video akışında ani sapma tespiti)
    """

    def __init__(
        self,
        safe_min: float = 0.5,
        safe_max: float = 4.5,
        warn_margin: float = 0.5,
        z_threshold: float = 2.5,
        window_size: int = 20,
    ):
        self.safe_min = safe_min
        self.safe_max = safe_max
        self.warn_margin = warn_margin
        self.z_threshold = z_threshold
        self.window_size = window_size
        self.history: list[float] = []

    def evaluate(self, value: float) -> dict:
        """Okunan tekil bir ölçüm değerini değerlendirir ve durum raporu döner."""
        reasons = []
        status = "NORMAL"

        # 1. Kural Tabanlı Aralık Kontrolü
        if value < self.safe_min or value > self.safe_max:
            status = "KRITIK ANOMALI"
            reasons.append(
                f"Güvenli çalışma aralığı ([{self.safe_min}, {self.safe_max}]) aşıldı."
            )
        elif (
            value < self.safe_min + self.warn_margin
            or value > self.safe_max - self.warn_margin
        ):
            status = "UYARI"
            reasons.append("Sınır değerlere (uyarı bölgesine) yaklaşıldı.")

        # 2. İstatistiksel Ani Sapma (Z-Score) Kontrolü
        z_score = 0.0
        if len(self.history) >= 5:
            recent = np.array(self.history[-self.window_size :], dtype=float)
            mean = float(np.mean(recent))
            std = float(np.std(recent))
            if std > 1e-5:
                z_score = abs((value - mean) / std)
                if z_score > self.z_threshold:
                    if status == "NORMAL":
                        status = "ISTATISTIKSEL ANOMALI"
                    reasons.append(f"Ani sıçrama tespit edildi (Z-Score: {z_score:.2f}).")

        self.history.append(value)

        return {
            "value": value,
            "status": status,
            "is_anomaly": status != "NORMAL",
            "z_score": round(z_score, 2),
            "reasons": reasons if reasons else ["Değer nominal sınırlar içinde."],
        }


if __name__ == "__main__":
    # Az önce analog_reader.py çıktısındaki 5 test değerini simüle edelim
    detector = IndustrialAnomalyDetector(safe_min=0.5, safe_max=4.5, warn_margin=0.5)
    sample_readings = [4.83, 3.70, 4.07, 5.77, 5.62]

    for idx, val in enumerate(sample_readings):
        res = detector.evaluate(val)
        print(f"Örnek {idx} | Değer: {val} bar -> Durum: {res['status']} | Açıklama: {res['reasons'][0]}")