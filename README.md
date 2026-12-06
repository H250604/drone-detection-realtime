# Phát hiện drone thời gian thực bằng YOLOv8n

Đồ án tốt nghiệp: **Nghiên cứu ứng dụng thị giác máy tính trong phát hiện drone thời gian thực**.
Giảng viên hướng dẫn: TS. Hà Minh Cường, ThS. Hoàng Tích Phúc.

Mô hình YOLOv8n (khởi tạo từ trọng số COCO) được huấn luyện trên bộ dữ liệu Seraphim và đóng gói thành ứng dụng Tkinter phát hiện drone theo thời gian thực từ webcam, file video hoặc file ảnh.

## Kết quả chính (mô hình v2, imgsz 1280)

| Chỉ số | Giá trị |
|---|---|
| Precision | 0,926 |
| Recall | 0,874 |
| mAP50 | 0,939 |
| mAP50-95 | 0,612 |
| Video thử nghiệm | phát hiện 319/319 khung |
| FPS (GPU RTX 2050) | khoảng 21 |

So sánh với mô hình v1 (imgsz 640): v1 mất dấu drone từ khoảng khung 278/319, v2 không mất dấu.
## Hình ảnh

![Đường cong huấn luyện](results.jpg)

![Giao diện ứng dụng](AnhGiaoDienApp.jpg)
## Bản chạy sẵn (Windows)

Tải ứng dụng đóng gói sẵn, không cần cài Python, tại mục [Releases](https://github.com/H250604/drone-detection-realtime/releases). Giải nén rồi chạy `realtime_app.exe` (dùng 7-Zip hoặc WinRAR để giải nén).
## Chạy nhanh

```bash
pip install -r requirements.txt
python realtime_app.py
```

Chọn nguồn đầu vào (webcam, file video, file ảnh), chỉnh ngưỡng conf, iou, imgsz rồi bấm **Bắt đầu**. File `best.pt` đặt cùng thư mục với `realtime_app.py`.

Chức năng: hiển thị FPS, độ trễ, số drone trong khung; chụp ảnh (phím S); nối hai ảnh chụp liên tiếp để đo dịch chuyển (lưu `toa_do.csv`); tự chuyển CPU/GPU.

## Demo trực tuyến

Bạn có thể thử mô hình trực tiếp trên trình duyệt: **(điền link Hugging Face Space vào đây)**

## Dữ liệu và giấy phép

- Bộ dữ liệu: Seraphim Drone Detection Dataset (83.483 ảnh, giấy phép CC BY 4.0). Dữ liệu không đi kèm trong repo.
- Mô hình dựa trên Ultralytics YOLOv8.
