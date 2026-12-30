# P1059 · Fixed-prefix trên OpenAI CLIP ViT-L/14

FP đạt **87,39 mAP@all trên Ext‑1 và 85,04 mAP@200 trên Ext‑2**. Cả hai split Sketchy đã dùng để phát triển. Chưa có kết luận trên tập độc lập. Khi tính mAP@all cho Ext‑2, FP đạt 79,72.

| Đầu ra | Ext‑1 mAP@all | Ext‑1 mAP@200 | Ext‑2 mAP@all | Ext‑2 mAP@200 |
|---|---:|---:|---:|---:|
| CLS gốc |46,69|75,86|43,18|66,29|
| AR, query theo ảnh, giữ residual và MLP |50,83|78,87|46,66|68,99|
| FAR, query cố định, giữ residual và MLP |57,31|78,60|50,30|68,36|
| NP, đọc patch với query theo ảnh |83,16|91,06|77,23|85,00|
| FP, đọc patch với query cố định |**87,39**|**91,15**|**79,72**|**85,04**|

## Phần tăng đến từ đâu?

Các chênh lệch dưới đây tính trên cùng truy vấn trước khi làm tròn. Khoảng tin cậy 95% dùng bootstrap ghép cặp theo cụm lớp, 10.000 lần, seed 42.

| So sánh | Ext‑1 mAP@all | Ext‑2 mAP@200 |
|---|---:|---:|
| FP so với CLS | +40,70 [34,65 đến 46,50] | +18,75 [11,60 đến 26,66] |
| NP so với AR | +32,33 [27,04 đến 37,43] | +16,01 [9,87 đến 23,01] |
| FP so với NP | +4,23 [1,92 đến 6,82] | +0,04 [−2,05 đến 2,06] |
| FP so với [FP B/16](../P1058/README.md) | +11,38 [7,95 đến 14,91] | +15,01 [10,69 đến 20,41] |

Giữ cùng query theo ảnh và cùng 256 patch, NP hơn AR ở cả 25/25 và 21/21 lớp. NP thay cả cách đọc cuối, bỏ đường residual CLS, MLP và các bias đầu ra. Thí nghiệm chưa tách riêng tác động của từng thành phần.

FP chỉ đổi query của NP. Trên mAP@all, FP hơn NP ở 20/25 lớp Ext‑1 và 11/21 lớp Ext‑2. Chênh lệch Ext‑2 là +2,49 [−0,20 đến 5,84]. Khi so ở mAP@200, Ext‑1 chỉ tăng 0,09 [−0,84 đến 0,88] và Ext‑2 tăng 0,04. Bằng chứng cho query cố định mạnh nhất trên Ext‑1 ở toàn gallery. Chưa thể quy chênh lệch L/14 và B/16 cho số patch vì cả trọng số và kiến trúc thay đổi.
## Giao thức và tái lập

Hai T4 chấm riêng Ext‑1 (14.179 sketch × 17.100 photo) và Ext‑2 (12.694 × 12.552). Giữ mọi photo trùng. Dùng RGB bilinear 224 × 224, FP32 và cosine. Mỗi ảnh đi qua encoder độc lập, không dùng text, ảnh seen, augmentation, hiệu chỉnh theo gallery hay TU. Chấm từng sketch với gallery cố định. 45 kiểm tra mỗi split có sai số 0 và thứ hạng khớp. Đã đối chiếu thứ tự truy vấn và dấu vân tay RGB gallery với P1058 và V114.

Sau 23 block, lấy K,V từ 256 patch đã chuẩn hóa ở đầu block 24. FP tạo Q từ CLS ban đầu cộng vị trí, qua ln_pre, ln_1 cuối và phép chiếu Q. NP dùng CLS đã qua 23 block. Cả hai gộp V theo softmax trên patch từng head, chiếu đầu ra, trừ trung bình theo kênh, nhân gain ln_post, chiếu visual và chuẩn hóa L2.

Chạy `download.py` trong `/kaggle/working/clip1059` để lấy checkpoint OpenAI đã kiểm SHA-256. Giải nén `fp1059a.tgz` vào thư mục trống trên Kaggle có Sketchy như V114. Chạy `CUDA_VISIBLE_DEVICES=0 python -Bu image/run.py 1` và `CUDA_VISIBLE_DEVICES=1 python -Bu image/run.py 2`. Để tái tính bảng từ ZIP, chạy `python report.py` rồi `python cutoff.py` khi có `../P1058` và `../../visual-2/V114/full1` từ [V114](https://github.com/HieuNM1804/training-free-ZS-SBIR-visual2-evidence/tree/d7fca4a/ket-qua/visual-2/V114). `cutoff.py` dùng được riêng với checks.csv và hai ZIP.

[Thiết kế](plan.md) · [Mã](image/experiments/one_sketch/worker.py) · [Điểm](scores.csv) · [Theo lớp](classes.csv) · [Chênh lệch](differences.csv) · [Độ sâu](cutoff.csv) · [Kiểm tra](checks.csv)
