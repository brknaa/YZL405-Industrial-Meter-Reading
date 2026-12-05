import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

from src.analog_reader import annotate_image, calculate_gauge_reading
from src.anomaly_detector import IndustrialAnomalyDetector
from src.digital_reader import DigitalMeterReader

st.set_page_config(page_title="Endüstriyel Gösterge & Anomali Tespiti", layout="wide")


@st.cache_resource
def load_yolo_model():
    return YOLO("models/best.pt")


@st.cache_resource
def load_ocr_reader():
    return DigitalMeterReader(use_gpu=False)


def main():
    st.title("Endüstriyel Analog & Dijital/HMI Gösterge Okuma ve Anomali Tespit Sistemi")
    st.markdown(
        "YOLOv8-Pose + Geometrik Açı Hesaplama ve Hibrit 7-Segment/EasyOCR destekli uçtan uca denetim arayüzü."
    )

    st.sidebar.header("Gösterge ve Anomali Ayarları")
    meter_type = st.sidebar.radio(
        "Gösterge Tipi", ["Analog Gösterge (İbreli)", "Dijital / HMI Ekran"]
    )

    if meter_type == "Analog Gösterge (İbreli)":
        min_scale = st.sidebar.number_input("Kadran Minimum Değeri", value=0.0, step=0.5)
        max_scale = st.sidebar.number_input("Kadran Maksimum Değeri", value=6.0, step=0.5)
    else:
        min_scale, max_scale = 0.0, 100.0
        digital_mode = st.sidebar.selectbox(
            "Dijital Okuma Yöntemi",
            ["7-Segment Sayaç (CV)", "HMI Panel (CLAHE + EasyOCR)"],
        )
        st.sidebar.markdown("**Ekran Alanı (ROI) Kırpma (%)**")
        crop_x = st.sidebar.slider("Yatay Aralık (Sol - Sağ %)", 0, 100, (25, 72))
        crop_y = st.sidebar.slider("Dikey Aralık (Üst - Alt %)", 0, 100, (20, 46))

    unit = st.sidebar.text_input("Ölçüm Birimi", value="bar")

    st.sidebar.divider()
    safe_min = st.sidebar.number_input("Güvenli Alt Sınır", value=0.5, step=0.1)
    safe_max = st.sidebar.number_input("Güvenli Üst Sınır", value=4.5, step=0.1)
    warn_margin = st.sidebar.number_input("Uyarı Payı (Margin)", value=0.5, step=0.1)

    yolo_model = load_yolo_model()
    detector = IndustrialAnomalyDetector(
        safe_min=safe_min, safe_max=safe_max, warn_margin=warn_margin
    )

    tab_img, tab_vid = st.tabs(["Görüntü Analizi", "Canlı Video Akışı Analizi"])

    with tab_img:
        uploaded_img = st.file_uploader(
            "Bir gösterge görüntüsü yükleyin (.png, .jpg, .jpeg)", type=["png", "jpg", "jpeg"]
        )

        if uploaded_img is not None:
            file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Orijinal Görüntü")
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)

            if meter_type == "Analog Gösterge (İbreli)":
                results = yolo_model.predict(img, imgsz=320, conf=0.4, verbose=False)[0]
                if results.keypoints is not None and len(results.keypoints.xy) > 0:
                    bbox = results.boxes.xyxy[0].cpu().numpy().tolist()
                    kpts = results.keypoints.xy[0].cpu().numpy()

                    reading = calculate_gauge_reading(kpts, min_scale=min_scale, max_scale=max_scale)
                    vis_img = annotate_image(img, bbox, reading, unit=unit)
                    eval_res = detector.evaluate(reading["value"])

                    with col2:
                        st.subheader("Tespit ve Okuma Sonucu")
                        st.image(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB), use_container_width=True)

                    st.divider()
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Okunan Değer", f"{reading['value']} {unit}")
                    m2.metric("Kadran Oranı", f"%{reading['ratio'] * 100:.1f}")
                    m3.metric("Sistem Durumu", eval_res["status"])

                    if eval_res["status"] == "NORMAL":
                        st.success(f"Durum: {eval_res['status']} — {eval_res['reasons'][0]}")
                    elif eval_res["status"] == "UYARI":
                        st.warning(f"Durum: {eval_res['status']} — {eval_res['reasons'][0]}")
                    else:
                        st.error(f"Durum: {eval_res['status']} — {' | '.join(eval_res['reasons'])}")
                else:
                    st.warning("Görüntüde analog kadran tespit edilemedi.")

            else:
                h, w = img.shape[:2]
                x1, x2 = int(w * crop_x[0] / 100), int(w * crop_x[1] / 100)
                y1, y2 = int(h * crop_y[0] / 100), int(h * crop_y[1] / 100)
                roi_img = img[y1:max(y1 + 10, y2), x1:max(x1 + 10, x2)]

                ocr_reader = load_ocr_reader()
                ocr_res = ocr_reader.read_value(roi_img, mode=digital_mode, auto_crop=False)
                with col2:
                    st.subheader("Kırpılmış ROI ve Segment Tespiti")
                    st.image(
                        cv2.cvtColor(ocr_res["debug_img"], cv2.COLOR_BGR2RGB),
                        caption=f"Aktif Yöntem: {ocr_res['method']}",
                        use_container_width=True,
                    )

                st.divider()
                if ocr_res["value"] is not None:
                    eval_res = detector.evaluate(ocr_res["value"])
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Okunan Dijital Değer", f"{ocr_res['value']} {unit}")
                    m2.metric("Güven Skoru", f"{ocr_res['confidence']}")
                    m3.metric("Sistem Durumu", eval_res["status"])

                    if eval_res["status"] == "NORMAL":
                        st.success(f"Durum: {eval_res['status']} — {eval_res['reasons'][0]}")
                    elif eval_res["status"] == "UYARI":
                        st.warning(f"Durum: {eval_res['status']} — {eval_res['reasons'][0]}")
                    else:
                        st.error(f"Durum: {eval_res['status']} — {' | '.join(eval_res['reasons'])}")
                else:
                    st.warning(
                        f"Tam sayısal değer çözülemedi (Ham çıktı: '{ocr_res['raw_text']}'). "
                        "Sol menüdeki Yatay/Dikey ROI sürgülerini yalnızca rakamları kapsayacak şekilde ayarlayın."
                    )

    with tab_vid:
        uploaded_vid = st.file_uploader(
            "Test videosu yükleyin (.mp4, .avi, .mov, .mkv, .webm)",
            type=["mp4", "avi", "mov", "mkv", "webm"],
        )
        frame_step = st.slider("Kare Atlama Adımı (Hız için)", min_value=1, max_value=15, value=5)

        if uploaded_vid is not None and st.button("Videoyu Analiz Et"):
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_vid.read())

            cap = cv2.VideoCapture(tfile.name)
            st_frame = st.empty()
            chart_placeholder = st.empty()

            records = []
            frame_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_step == 0:
                    results = yolo_model.predict(frame, imgsz=320, conf=0.4, verbose=False)[0]
                    if results.keypoints is not None and len(results.keypoints.xy) > 0:
                        bbox = results.boxes.xyxy[0].cpu().numpy().tolist()
                        kpts = results.keypoints.xy[0].cpu().numpy()

                        reading = calculate_gauge_reading(
                            kpts, min_scale=min_scale, max_scale=max_scale
                        )
                        eval_res = detector.evaluate(reading["value"])
                        vis_frame = annotate_image(frame, bbox, reading, unit=unit)

                        st_frame.image(
                            cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB),
                            caption=f"Kare {frame_idx} | Durum: {eval_res['status']}",
                            use_container_width=True,
                        )
                        records.append(
                            {
                                "Kare": frame_idx,
                                "Okunan Değer": reading["value"],
                                "Durum": eval_res["status"],
                            }
                        )

                frame_idx += 1

            cap.release()
            if records:
                df_res = pd.DataFrame(records)
                st.subheader("Video Boyunca Ölçüm Değişimi")
                chart_placeholder.line_chart(df_res.set_index("Kare")["Okunan Değer"])
                st.dataframe(df_res, use_container_width=True)


if __name__ == "__main__":
    main()