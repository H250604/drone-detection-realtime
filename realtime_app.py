# realtime_app.py - Giao dien phat hien UAV thoi gian thuc (Tkinter)
import sys
import os
import time
import math
import csv
import threading
import tkinter as tk


def _show_splash():
    s = tk.Tk()
    s.overrideredirect(True)
    w, h = 380, 90
    x = (s.winfo_screenwidth() - w) // 2
    y = (s.winfo_screenheight() - h) // 2
    s.geometry(f"{w}x{h}+{x}+{y}")
    s.configure(bg="#1e1e1e")
    tk.Label(s, text="Đang khởi động, vui lòng chờ...", fg="white",
             bg="#1e1e1e", font=("Segoe UI", 12)).pack(expand=True)
    s.update()
    return s


_splash = _show_splash()

import numpy as np
import cv2
import torch
from PIL import Image, ImageTk
from tkinter import ttk, filedialog
from ultralytics import YOLO

_splash.destroy()

APP_TITLE = "Phát hiện UAV thời gian thực"

if getattr(sys, "frozen", False):
    BASE_PATH = sys._MEIPASS                      # thư mục tạm khi chạy từ exe
    APP_DIR = os.path.dirname(sys.executable)     # thư mục chứa exe
else:
    BASE_PATH = os.path.dirname(os.path.abspath(__file__))
    APP_DIR = BASE_PATH

MODEL_PATH = os.path.join(BASE_PATH, "best.pt")


def pick_device():
    """Trả về (device, mô tả). GPU chỉ dùng khi compute capability >= 7.5."""
    if not torch.cuda.is_available():
        return "cpu", "CPU (không có GPU NVIDIA)"
    major, minor = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    if (major, minor) < (7, 5):
        return "cpu", f"CPU ({name} quá cũ, CC {major}.{minor})"
    try:
        torch.zeros(8, device="cuda") + 1
        torch.cuda.synchronize()
        return 0, f"GPU ({name}, CC {major}.{minor})"
    except Exception:
        return "cpu", f"CPU ({name} không tương thích)"


def read_image(path):
    """Đọc ảnh, an toàn với đường dẫn có dấu tiếng Việt."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_image(path, frame):
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        raise IOError("Không mã hóa được ảnh")
    buf.tofile(path)


def track_metrics(track):
    """Khoảng cách (px), hướng (độ, 0 = sang phải, 90 = lên), tốc độ (px/s), dt (s)."""
    (x1, y1, t1), (x2, y2, t2) = track
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    dt = max(t2 - t1, 1e-6)
    ang = math.degrees(math.atan2(-dy, dx)) % 360
    return dist, ang, dist / dt, dt


def put_label(frame, text, org, scale, color, thick):
    """Chữ có viền đen để dễ đọc trên mọi nền (chỉ ký tự ASCII)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, org, font, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, font, scale, color, thick, cv2.LINE_AA)


def draw_track(frame, track):
    """Vẽ trọng tâm ô phát hiện của 2 lần chụp liên tiếp và đường nối."""
    if not track:
        return frame
    h, w = frame.shape[:2]
    k = max(1.0, max(h, w) / 640.0)
    r = int(7 * k)
    th = max(2, int(2 * k))
    fs = 0.6 * k
    pts = [(int(round(x)), int(round(y))) for x, y, _ in track]
    orange, red, yellow = (0, 165, 255), (0, 0, 255), (0, 255, 255)
    if len(pts) == 2:
        length = max(math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]), 1.0)
        ux, uy = (pts[1][0] - pts[0][0]) / length, (pts[1][1] - pts[0][1]) / length
        a = (int(pts[0][0] + ux * (r + 1)), int(pts[0][1] + uy * (r + 1)))
        b = (int(pts[1][0] - ux * (r + 2)), int(pts[1][1] - uy * (r + 2)))
        if length > 2 * r + 6:                     # đủ dài mới vẽ mũi tên
            cv2.arrowedLine(frame, a, b, yellow, th, cv2.LINE_AA,
                            tipLength=min(0.4, 18 * k / max(length - 2 * r, 1.0)))
        dist, _ang, _speed, dt = track_metrics(track)
        mid = ((pts[0][0] + pts[1][0]) // 2 + int(8 * k),
               (pts[0][1] + pts[1][1]) // 2 - int(8 * k))
        put_label(frame, f"{dist:.0f}px / {dt:.1f}s", mid, fs, yellow, th)
    cv2.circle(frame, pts[0], r, orange, th, cv2.LINE_AA)
    put_label(frame, "1", (pts[0][0] + r + 3, pts[0][1] - r - 3), fs, orange, th)
    if len(pts) == 2:
        cv2.circle(frame, pts[1], r, red, -1, cv2.LINE_AA)
        put_label(frame, "2", (pts[1][0] + r + 3, pts[1][1] - r - 3), fs, red, th)
    return frame


class App:
    def __init__(self, root):
        self.root = root
        root.title(APP_TITLE)
        root.geometry("1200x860")
        root.minsize(900, 640)

        self.model = None
        self.device = "cpu"
        self.device_text = "Đang tải model..."
        self.running = False
        self.thread = None
        self.worker_done = False
        self.path = ""
        self.lock = threading.Lock()
        self.params = {"conf": 0.40, "iou": 0.50, "imgsz": 1280, "version": 0}
        self.latest = None
        self._shown = None
        self.summary = ""
        self.snap_count = 0
        self.last_auto = 0.0
        self.auto_snap = tk.BooleanVar(value=False)
        self.auto_flag = False
        self.snap_interval = 2.0
        self.interval_var = tk.StringVar(value="2.0")
        self.track = []          # tối đa 2 điểm: (x, y, thời điểm)

        self.build_ui()
        root.bind("<Key-s>", self.snapshot)
        root.bind("<Key-S>", self.snapshot)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        threading.Thread(target=self.load_model, daemon=True).start()
        self.refresh()

    # ---------- giao diện ----------
    def build_ui(self):
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(main, bg="#111111", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.create_text(400, 300, fill="#aaaaaa", font=("Segoe UI", 13),
                                text="Chọn nguồn đầu vào rồi bấm Bắt đầu",
                                tags="hint")

        side = ttk.Frame(main, padding=(10, 0, 0, 0), width=300)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)

        # Nguồn đầu vào
        src = ttk.LabelFrame(side, text="Nguồn đầu vào", padding=8)
        src.pack(fill="x")
        self.src_kind = tk.StringVar(value="webcam")
        row = ttk.Frame(src)
        row.pack(fill="x")
        ttk.Radiobutton(row, text="Webcam", value="webcam",
                        variable=self.src_kind).pack(side="left")
        ttk.Label(row, text="  số:").pack(side="left")
        self.cam_idx = tk.StringVar(value="0")
        ttk.Spinbox(row, from_=0, to=9, width=3,
                    textvariable=self.cam_idx).pack(side="left")
        ttk.Radiobutton(src, text="File video", value="video",
                        variable=self.src_kind).pack(anchor="w")
        ttk.Radiobutton(src, text="File ảnh", value="image",
                        variable=self.src_kind).pack(anchor="w")
        ttk.Button(src, text="Chọn file...",
                   command=self.choose_file).pack(fill="x", pady=(4, 0))
        self.file_label = ttk.Label(src, text="(chưa chọn file)",
                                    foreground="#666666", wraplength=260)
        self.file_label.pack(anchor="w")

        # Thông số
        par = ttk.LabelFrame(side, text="Thông số", padding=8)
        par.pack(fill="x", pady=(8, 0))
        self.conf_var = tk.StringVar(value="0.40")
        self.iou_var = tk.StringVar(value="0.50")
        self.make_slider(par, "Ngưỡng tin cậy (conf)", 0.05, 0.95, 0.40,
                         self.conf_var, self.on_conf)
        self.make_slider(par, "Ngưỡng NMS (iou)", 0.10, 0.90, 0.50,
                         self.iou_var, self.on_iou)
        r = ttk.Frame(par)
        r.pack(fill="x", pady=(4, 0))
        ttk.Label(r, text="Kích thước ảnh (imgsz):").pack(side="left")
        self.imgsz_box = ttk.Combobox(r, values=(640, 960, 1280), width=6,
                                      state="readonly")
        self.imgsz_box.set(1280)
        self.imgsz_box.pack(side="right")
        self.imgsz_box.bind("<<ComboboxSelected>>", self.on_imgsz)
        ttk.Label(par, text="imgsz lớn: bắt UAV nhỏ tốt hơn nhưng FPS thấp hơn",
                  foreground="#666666", wraplength=260).pack(anchor="w")

        # Điều khiển
        ctl = ttk.Frame(side)
        ctl.pack(fill="x", pady=(8, 0))
        self.btn_start = ttk.Button(ctl, text="Bắt đầu", command=self.start,
                                    state="disabled")
        self.btn_start.pack(side="left", expand=True, fill="x")
        self.btn_stop = ttk.Button(ctl, text="Dừng", command=self.stop,
                                   state="disabled")
        self.btn_stop.pack(side="left", expand=True, fill="x", padx=(6, 0))
        snap = ttk.Frame(side)
        snap.pack(fill="x", pady=(6, 0))
        ttk.Button(snap, text="Chụp ảnh (phím S)",
                   command=self.snapshot).pack(side="left", expand=True, fill="x")
        ttk.Button(snap, text="Mở thư mục ảnh",
                   command=self.open_folder).pack(side="left", expand=True,
                                                  fill="x", padx=(6, 0))
        auto = ttk.Frame(side)
        auto.pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(auto, text="Tự chụp khi thấy UAV, mỗi",
                        variable=self.auto_snap,
                        command=self.on_auto).pack(side="left")
        ttk.Spinbox(auto, from_=0.5, to=60, increment=0.5, width=5,
                    textvariable=self.interval_var).pack(side="left", padx=(4, 2))
        ttk.Label(auto, text="giây").pack(side="left")
        self.interval_var.trace_add("write", self.on_interval)

        # Số liệu
        st = ttk.LabelFrame(side, text="Số liệu trực tiếp", padding=8)
        st.pack(fill="x", pady=(8, 0))
        self.stat_vars = {}
        for key, label in [("device", "Thiết bị"), ("fps", "FPS hiện tại"),
                           ("fps_avg", "FPS trung bình"),
                           ("infer", "Độ trễ inference"),
                           ("count", "Số UAV trong khung"),
                           ("conf", "Conf cao nhất"),
                           ("rate", "Tỉ lệ khung có UAV"),
                           ("frames", "Số khung đã xử lý"),
                           ("snaps", "Số ảnh đã chụp")]:
            rowf = ttk.Frame(st)
            rowf.pack(fill="x")
            ttk.Label(rowf, text=label + ":").pack(side="left")
            v = tk.StringVar(value="-")
            ttk.Label(rowf, textvariable=v,
                      font=("Segoe UI", 9, "bold")).pack(side="right")
            self.stat_vars[key] = v
        self.stat_vars["device"].set(self.device_text)

        tr = ttk.LabelFrame(side, text="Đường nối 2 ảnh liên tiếp", padding=8)
        tr.pack(fill="x", pady=(8, 0))
        for key, label in [("p1", "Điểm 1 (trước)"), ("p2", "Điểm 2 (sau)"),
                           ("move", "Dịch chuyển")]:
            rowf = ttk.Frame(tr)
            rowf.pack(fill="x")
            ttk.Label(rowf, text=label + ":").pack(side="left")
            v = tk.StringVar(value="-")
            ttk.Label(rowf, textvariable=v,
                      font=("Segoe UI", 9, "bold")).pack(side="right")
            self.stat_vars[key] = v
        ttk.Label(tr, text="Hướng: 0° = sang phải, 90° = lên trên (trong ảnh)",
                  foreground="#666666", wraplength=260).pack(anchor="w")
        ttk.Button(tr, text="Xóa đường nối",
                   command=self.reset_track).pack(fill="x", pady=(4, 0))

        self.summary_label = ttk.Label(side, text="", foreground="#0a5",
                                       wraplength=280, justify="left")
        self.summary_label.pack(anchor="w", pady=(6, 0))

        self.status = tk.StringVar(value="Đang tải model...")
        ttk.Label(self.root, textvariable=self.status, relief="sunken",
                  anchor="w", padding=(6, 2)).pack(side="bottom", fill="x")

    def make_slider(self, parent, text, lo, hi, init, var, cmd):
        f = ttk.Frame(parent)
        f.pack(fill="x", pady=(0, 4))
        top = ttk.Frame(f)
        top.pack(fill="x")
        ttk.Label(top, text=text).pack(side="left")
        ttk.Label(top, textvariable=var,
                  font=("Segoe UI", 9, "bold")).pack(side="right")
        s = ttk.Scale(f, from_=lo, to=hi, orient="horizontal", command=cmd)
        s.set(init)
        s.pack(fill="x")

    def set_status(self, text):
        self.status.set(text)

    # ---------- thông số ----------
    def bump(self, key, value):
        with self.lock:
            self.params[key] = value
            self.params["version"] += 1

    def on_conf(self, v):
        x = round(float(v), 2)
        self.conf_var.set(f"{x:.2f}")
        self.bump("conf", x)

    def on_iou(self, v):
        x = round(float(v), 2)
        self.iou_var.set(f"{x:.2f}")
        self.bump("iou", x)

    def on_auto(self):
        self.auto_flag = bool(self.auto_snap.get())

    def on_interval(self, *_):
        try:
            v = float(self.interval_var.get().replace(",", "."))
        except ValueError:
            return
        if v >= 0.2:
            self.snap_interval = min(v, 3600.0)

    def reset_track(self):
        with self.lock:
            self.track = []
        self.set_status("Đã xóa đường nối.")

    def on_imgsz(self, _event=None):
        self.bump("imgsz", int(self.imgsz_box.get()))

    # ---------- model ----------
    def load_model(self):
        try:
            self.device, self.device_text = pick_device()
            self.model = YOLO(MODEL_PATH)
            self.root.after(0, self.model_ready)
        except Exception as e:
            self.root.after(0, lambda: self.set_status(f"Lỗi tải model: {e}"))

    def model_ready(self):
        self.stat_vars["device"].set(self.device_text)
        self.btn_start.config(state="normal")
        self.set_status("Sẵn sàng. Chọn nguồn đầu vào rồi bấm Bắt đầu.")

    # ---------- nguồn ----------
    def choose_file(self):
        kind = self.src_kind.get()
        if kind == "image":
            types = [("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả", "*.*")]
        else:
            types = [("Video", "*.mp4 *.avi *.mov *.mkv *.webm"), ("Tất cả", "*.*")]
            if kind == "webcam":
                self.src_kind.set("video")
        p = filedialog.askopenfilename(title="Chọn file", filetypes=types)
        if p:
            self.path = p
            self.file_label.config(text=os.path.basename(p), foreground="#000000")

    # ---------- chạy / dừng ----------
    def start(self):
        if self.model is None or self.running:
            return
        kind = self.src_kind.get()
        if kind in ("video", "image") and not (self.path and os.path.exists(self.path)):
            self.choose_file()
            if not (self.path and os.path.exists(self.path)):
                return
            kind = self.src_kind.get()
        source = self.path if kind in ("video", "image") else int(self.cam_idx.get() or 0)
        self.summary_label.config(text="")
        self.canvas.delete("hint")
        self.latest = None
        with self.lock:
            self.track = []
        self.last_auto = 0.0
        self.worker_done = False
        self.running = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.set_status("Đang chạy... (bấm S để chụp ảnh)")
        self.thread = threading.Thread(target=self.worker, args=(kind, source),
                                       daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        self.set_status("Đang dừng...")

    def on_close(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2)
        self.root.destroy()

    def worker(self, kind, source):
        cap = None
        img = None
        dts, infer_list = [], []
        frames = det_frames = 0
        last_version = -1
        t_prev = time.time()
        try:
            if kind == "image":
                img = read_image(source)
                if img is None:
                    raise IOError("Không đọc được ảnh")
            else:
                if kind == "webcam" and sys.platform == "win32":
                    cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
                else:
                    cap = cv2.VideoCapture(source)
                if not cap.isOpened():
                    raise IOError("Không mở được nguồn video/webcam")
            while self.running:
                if img is not None:
                    if self.params["version"] == last_version:
                        time.sleep(0.03)
                        continue
                    frame = img.copy()
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                with self.lock:
                    p = dict(self.params)
                last_version = p["version"]
                res = self.model.predict(frame, conf=p["conf"], iou=p["iou"],
                                         imgsz=p["imgsz"], device=self.device,
                                         verbose=False)[0]
                annotated = res.plot()
                n = len(res.boxes)
                confs = res.boxes.conf.tolist() if n else []
                now = time.time()
                dt = now - t_prev
                t_prev = now
                frames += 1
                if frames > 1 and img is None:       # bỏ khung đầu (khởi động)
                    dts.append(dt)
                infer_list.append(res.speed["inference"])
                center = best = None
                if n:
                    det_frames += 1
                    i = max(range(n), key=lambda k: confs[k])
                    x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
                    center = ((x1 + x2) / 2, (y1 + y2) / 2)   # trọng tâm ô vuông
                    best = confs[i]
                    if self.auto_flag and now - self.last_auto >= self.snap_interval:
                        self.last_auto = now
                        try:
                            self.take_snapshot(annotated, center, best)
                        except Exception:
                            pass
                recent = dts[-20:]
                fps = len(recent) / sum(recent) if recent else 0.0
                fps_avg = len(dts) / sum(dts) if dts else 0.0
                stats = {
                    "fps": fps if img is None else None,
                    "fps_avg": fps_avg if img is None else None,
                    "infer": res.speed["inference"],
                    "count": n,
                    "conf": max(confs) if confs else None,
                    "rate": det_frames / frames,
                    "frames": frames,
                    "center": center,
                    "best": best,
                }
                self.latest = (annotated, stats)
        except Exception as e:
            self.summary = f"Lỗi: {e}"
        else:
            if frames:
                avg_fps = len(dts) / sum(dts) if dts else 0.0
                self.summary = (
                    f"Phiên vừa rồi: {frames} khung, "
                    + (f"FPS TB {avg_fps:.1f}, " if img is None else "")
                    + f"độ trễ {sum(infer_list) / len(infer_list):.1f} ms, "
                    f"có UAV ở {det_frames / frames * 100:.0f}% khung."
                )
        finally:
            if cap is not None:
                cap.release()
            self.running = False
            self.worker_done = True

    # ---------- chụp ảnh ----------
    def snap_dir(self):
        for base in (APP_DIR, os.path.expanduser("~")):
            folder = os.path.join(base, "anh_chup")
            try:
                os.makedirs(folder, exist_ok=True)
                return folder
            except OSError:
                continue
        return APP_DIR

    def save_frame(self, frame):
        name = time.strftime("uav_%Y%m%d_%H%M%S") + f"_{self.snap_count + 1}.jpg"
        path = os.path.join(self.snap_dir(), name)
        save_image(path, frame)
        self.snap_count += 1
        return path

    def take_snapshot(self, annotated, center, conf=None):
        """Lưu ảnh; nếu có UAV thì thêm điểm trọng tâm và vẽ đường nối 2 điểm."""
        now = time.time()
        with self.lock:
            if center is not None:
                self.track.append((center[0], center[1], now))
                self.track = self.track[-2:]
            track = list(self.track)
        img = draw_track(annotated.copy(), track)
        path = self.save_frame(img)
        try:
            self.log_point(path, center, conf, track)
        except Exception:
            pass
        return path

    def log_point(self, path, center, conf, track):
        csv_path = os.path.join(self.snap_dir(), "toa_do.csv")
        new = not os.path.exists(csv_path)
        if len(track) == 2 and center is not None:
            dist, ang, speed, _dt = track_metrics(track)
            move = [f"{dist:.1f}", f"{ang:.1f}", f"{speed:.1f}"]
        else:
            move = ["", "", ""]
        with open(csv_path, "a", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["thoi_gian", "file", "x", "y", "conf",
                            "khoang_cach_px", "huong_do", "toc_do_px_s"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), os.path.basename(path),
                        "" if center is None else f"{center[0]:.1f}",
                        "" if center is None else f"{center[1]:.1f}",
                        "" if conf is None else f"{conf:.3f}"] + move)

    def snapshot(self, _event=None):
        item = self.latest
        if item is None:
            self.set_status("Chưa có khung hình để chụp.")
            return
        try:
            st = item[1]
            path = self.take_snapshot(item[0], st.get("center"), st.get("best"))
            self.set_status(f"Đã lưu ảnh: {path}")
        except Exception as e:
            self.set_status(f"Không lưu được ảnh: {e}")

    def open_folder(self):
        folder = self.snap_dir()
        try:
            if sys.platform == "win32":
                os.startfile(folder)
            else:
                import subprocess
                subprocess.Popen(["xdg-open", folder])
        except Exception as e:
            self.set_status(f"Không mở được thư mục: {e}")

    # ---------- cập nhật giao diện ----------
    def refresh(self):
        item = self.latest
        if item is not None and item is not self._shown:
            self._shown = item
            frame, st = item
            self.show(frame)
            sv = self.stat_vars
            sv["fps"].set("-" if st["fps"] is None else f"{st['fps']:.1f}")
            sv["fps_avg"].set("-" if st["fps_avg"] is None else f"{st['fps_avg']:.1f}")
            sv["infer"].set(f"{st['infer']:.1f} ms")
            sv["count"].set(str(st["count"]))
            sv["conf"].set("-" if st["conf"] is None else f"{st['conf']:.2f}")
            sv["rate"].set(f"{st['rate'] * 100:.0f} %")
            sv["frames"].set(str(st["frames"]))
        self.stat_vars["snaps"].set(str(self.snap_count))
        self.update_track_stats()
        if self.worker_done:
            self.worker_done = False
            self.btn_start.config(state="normal")
            self.btn_stop.config(state="disabled")
            self.summary_label.config(text=self.summary)
            self.set_status("Đã dừng. Có thể bấm Bắt đầu để chạy lại.")
        self.root.after(30, self.refresh)

    def update_track_stats(self):
        with self.lock:
            track = list(self.track)
        sv = self.stat_vars
        fmt = lambda t: f"({t[0]:.0f}, {t[1]:.0f})"
        sv["p1"].set(fmt(track[0]) if len(track) >= 1 else "-")
        sv["p2"].set(fmt(track[1]) if len(track) >= 2 else "-")
        if len(track) == 2:
            dist, ang, speed, _dt = track_metrics(track)
            sv["move"].set(f"{dist:.0f} px · {ang:.0f}° · {speed:.0f} px/s")
        else:
            sv["move"].set("-")

    def show(self, frame):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 50 or ch < 50:
            cw, ch = 800, 600
        with self.lock:
            track = list(self.track)
        if track:
            frame = draw_track(frame.copy(), track)
        h, w = frame.shape[:2]
        scale = min(cw / w, ch / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        rgb = cv2.cvtColor(cv2.resize(frame, (nw, nh)), cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("frame")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, tags="frame")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
