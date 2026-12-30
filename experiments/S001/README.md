# S001 · Thử nghiệm ảnh–ảnh trên Sketchy

[Báo cáo](report.md) · [Kế hoạch đầu tiên](plan.md) · [Mọi cấu hình](results.csv) · [Phân tích theo lớp](class_metrics.csv)

Chạy `python verify.py` tại thư mục này để kiểm tra hai tệp gốc theo SHA-256, đối chiếu kết quả theo truy vấn và tạo lại các CSV bằng NumPy. Các bảng tham chiếu là 10 cột AP từ V114, đã kiểm tra thứ tự truy vấn, lớp và AP của FP. Mã kiểm tra chữ ký tệp áp dụng cho bản lưu này.

Để chạy lại từ dữ liệu Sketchy, trên Linux có hai GPU T4, libseccomp, Python, PyTorch, TorchMetrics, NumPy, SciPy, Pillow và tqdm, đặt `FP_ROOT` tới Sketchy có hai thư mục `sketch` và `photo`, `FP_CLIP` tới `ViT-B-32.pt`, `FP_RUN` tới thư mục kết quả mới. Chạy `python src/replay.py`. Mỗi GPU xử lý một split. Môi trường gốc dùng torch 2.11.0+cu130 và torchmetrics 1.9.0. `src/executed.json` lưu dấu kiểm mã đã chạy. Script điều phối tái lập tuần tự từng bước trên mỗi GPU. Lần đo thực tế có các bước chạy xen kẽ qua research.ipynb. Tệp views.log ghi lỗi cú pháp gọi argsort lượt đầu, đã sửa và chạy xong trong intervene.log. Bản lưu không chứa ảnh, checkpoint hoặc ma trận embedding.
