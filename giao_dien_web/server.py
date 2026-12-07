# -*- coding: utf-8 -*-
"""
Flask server hiển thị camera và kết quả nhận diện AI.

Chạy:
  python3 giao_dien_web/server.py
      Nhận ảnh từ camera_sender.py và tự nhận diện trên Orin.

  python3 giao_dien_web/server.py --relay
      Chỉ phát lại ảnh + JSON do chương trình bên ngoài gửi sang.
"""

from flask import Flask, request, jsonify, Response, render_template
from datetime import datetime
import argparse
import csv
from pathlib import Path
import sys
import json
import threading
import time

app = Flask(__name__)

latest_data = {}
latest_frame = None
lock = threading.Lock()

# Chỉ giữ frame mới nhất để tránh hàng đợi ảnh bị ùn.
camera = threading.Condition()
pending = None
relay = False

TIMEOUT_CAMERA = 2.0
JPEG_QUALITY = 80
FILE_DIEM_DANH = Path(__file__).resolve().parents[1] / "diem_danh.csv"
SO_DONG_LICH_SU = 100


def ket_qua(jpg, data):
    """Cập nhật ảnh và dữ liệu mới nhất cho giao diện web."""
    global latest_frame, latest_data

    with lock:
        latest_frame = jpg
        latest_data = (
            {"time": datetime.now().strftime("%H:%M:%S"), **data}
            if data else {}
        )


def ve_khung_khuon_mat(image, faces):
    """
    Vẽ khung xanh và nhãn lên ảnh.

    Theo buoc6_nhan_dien.py:
      face["khung"] = (x1, y1, x2, y2)
      face["ten"] = tên người / "Nguoi la" / "?"
      face["xs"] = mảng xác suất hoặc None
      face["tu_luc"] = None nếu khuôn mặt không còn xuất hiện ở frame hiện tại
    """
    import cv2

    h, w = image.shape[:2]

    for face in faces:
        # Chỉ vẽ những khuôn mặt đang xuất hiện ở frame hiện tại.
        if face.get("tu_luc") is None:
            continue

        khung = face.get("khung")
        if not khung or len(khung) != 4:
            continue

        x1, y1, x2, y2 = [int(v) for v in khung]

        # Giới hạn tọa độ trong kích thước ảnh.
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        ten = face.get("ten") or "?"
        xs = face.get("xs")

        if xs is not None:
            confidence = float(xs.max())
            nhan = f"{ten} ({confidence * 100:.1f}%)"
        else:
            nhan = str(ten)

        # Khung xanh lá.
        mau = (0, 255, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), mau, 2)

        # Nền nhãn để chữ dễ đọc.
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(
            nhan, font, scale, thickness
        )

        label_y = max(y1, text_h + baseline + 8)
        cv2.rectangle(
            image,
            (x1, label_y - text_h - baseline - 6),
            (min(w - 1, x1 + text_w + 8), label_y + 3),
            mau,
            -1
        )
        cv2.putText(
            image,
            nhan,
            (x1 + 4, label_y - 2),
            font,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA
        )

    return image


def nhan_dien(nd, lm, stop):
    """Worker nhận frame, gọi bước 6, vẽ khung và cập nhật ảnh cho web."""
    global pending

    import buoc6_nhan_dien as B
    import cv2
    import numpy as np

    xoay = B.T.XOAY_DU_PHONG if isinstance(B.T.XOAY, str) else B.T.XOAY
    last = None
    ts = 0
    fps = 0.0

    while not stop.is_set():
        with camera:
            camera.wait_for(
                lambda: pending is not None or stop.is_set(),
                timeout=0.25
            )
            item, pending = pending, None

        if stop.is_set():
            break

        if item is None:
            if last is not None and time.monotonic() - last >= TIMEOUT_CAMERA:
                nd.theo_doi.clear()
                last = None

                notice = np.zeros((240, 480, 3), np.uint8)
                cv2.putText(
                    notice,
                    "Mat tin hieu camera",
                    (35, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2
                )
                ok, encoded = cv2.imencode(".jpg", notice)
                if ok:
                    ket_qua(encoded.tobytes(), {})
            continue

        received, jpg = item

        try:
            frame = cv2.imdecode(
                np.frombuffer(jpg, np.uint8),
                cv2.IMREAD_COLOR
            )
            if frame is None:
                raise ValueError("JPEG không đọc được")

            if last is None or received - last > B.GIU_MAT:
                nd.theo_doi.clear()
                fps = 0.0
            else:
                fps = 0.9 * fps + 0.1 / max(received - last, 0.001)

            last = received
            ts = max(ts + 1, int(received * 1000))

            # Bước 6 trả về ảnh đã chuẩn bị và danh sách khuôn mặt.
            image, faces = B.xu_ly_khung(
                frame, xoay, nd, lm, ts, fps
            )

            # Vẽ khung xanh + tên + độ tin cậy ngay trên server.
            image = ve_khung_khuon_mat(image, faces)

            visible = [
                m for m in faces
                if m.get("tu_luc") is not None
            ]
            candidates = [
                m for m in visible
                if m.get("xs") is not None
            ]

            best = max(
                candidates,
                key=lambda m: float(m["xs"].max()),
                default=None
            )

            data = {
                "name": (
                    best["ten"] if best
                    else ("?" if visible else "Khong co khuon mat")
                ),
                "confidence": (
                    float(best["xs"].max()) if best else None
                ),
                "count": len(visible)
            }

            ok, buf = cv2.imencode(
                ".jpg",
                image,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            if ok:
                ket_qua(buf.tobytes(), data)

        except Exception:
            nd.theo_doi.clear()
            app.logger.exception("Lỗi xử lý ảnh từ laptop")


# Giới hạn ảnh nhận được: 5 MB.
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload_frame", methods=["POST"])
def upload_frame():
    global latest_frame, pending

    image_bytes = request.get_data()

    if not image_bytes:
        return jsonify({"error": "Không có dữ liệu ảnh"}), 400

    if relay:
        with lock:
            latest_frame = image_bytes
    else:
        if not image_bytes.startswith(bytes.fromhex("ffd8ff")):
            return jsonify({"error": "Cần ảnh JPEG"}), 400

        with camera:
            pending = (time.monotonic(), image_bytes)
            camera.notify()

    return jsonify({"status": "success"})


@app.route("/receive", methods=["POST"])
def receive_data():
    global latest_data

    if not relay:
        return jsonify({
            "error": "Orin tự tạo kết quả nhận diện"
        }), 409

    try:
        data = request.get_json(force=True)

        if not isinstance(data, dict):
            return jsonify({"error": "JSON phải là object"}), 400

        with lock:
            latest_data = {
                "time": datetime.now().strftime("%H:%M:%S"),
                **data
            }

        print(json.dumps(
            latest_data,
            indent=4,
            ensure_ascii=False
        ))

        return jsonify({"status": "success"})

    except Exception as e:
        return jsonify({"error": str(e)}), 400


def generate_frames():
    """Phát ảnh MJPEG mới nhất cho trình duyệt."""
    while True:
        with lock:
            frame = latest_frame

        if frame is None:
            time.sleep(0.1)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: " + str(len(frame)).encode() +
            b"\r\n\r\n" + frame + b"\r\n"
        )

        time.sleep(1 / 15)


@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache"
        }
    )


@app.route("/data")
def get_data():
    with lock:
        data = latest_data.copy()

    return jsonify(data)


@app.route("/history")
def get_history():
    if not FILE_DIEM_DANH.exists():
        return jsonify({"records": [], "total": 0})

    with FILE_DIEM_DANH.open("r", newline="", encoding="utf-8-sig") as file:
        records = list(csv.DictReader(file))

    return jsonify({
        "records": records[-SO_DONG_LICH_SU:][::-1],
        "total": len(records)
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--relay",
        action="store_true",
        help="Chỉ hiển thị ảnh và JSON từ AI bên ngoài"
    )
    relay = parser.parse_args().relay

    if relay:
        app.run(
            host="0.0.0.0",
            port=5000,
            threaded=True
        )
    else:
        # Thêm thư mục gốc dự án để import buoc6_nhan_dien.py.
        sys.path.insert(
            0,
            str(Path(__file__).resolve().parents[1])
        )

        import buoc6_nhan_dien as B

        model = B.NhanDien()
        stop = threading.Event()

        with B.tao_bo_tim_mat() as detector:
            worker = threading.Thread(
                target=nhan_dien,
                args=(model, detector, stop),
                daemon=True
            )
            worker.start()

            try:
                print(
                    "Orin đang chờ hình từ laptop (cổng 5000).",
                    flush=True
                )
                app.run(
                    host="0.0.0.0",
                    port=5000,
                    threaded=True,
                    use_reloader=False
                )
            finally:
                stop.set()
                with camera:
                    camera.notify_all()
                worker.join(timeout=3)
