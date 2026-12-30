# P1061 · DINOv2 có bổ sung thông tin cho CLIP không?

Đây là chẩn đoán hậu kiểm trên AP đã lưu. Chưa chạy mô hình kết hợp. Dùng Ext‑1 mAP@all và Ext‑2 mAP@200. Chạy `python paired.py` với các thư mục [P1057](../P1057), [P1058](../P1058), [P1059](../P1059) và [P1060](../P1060) cùng cấp. Mã kiểm tra SHA, thứ tự truy vấn, nhãn và dấu vân tay RGB gallery trên cả 8 ZIP. Không dùng TU.

| Mốc | DINOv2-B/14 NP-LS thắng trên bao nhiêu sketch, Ext‑1 / Ext‑2 | Mức tăng nếu luôn chọn đúng theo AP, Ext‑1 / Ext‑2 |
|---|---:|---:|
| FP B/32 | 41,48% / 37,20% | 7,14 / 9,53 |
| FP B/16 | 24,25% / 30,12% | 4,26 / 7,29 |
| FP L/14 | 12,74% / 10,82% | 1,55 / 2,20 |
| Tốt nhất trong 5 cách đọc B/32 cho từng sketch | 38,20% / 28,52% | 6,31 / 5,98 |

Dòng cuối lấy AP cao nhất giữa CLS, AR, FAR, NP và FP cho từng truy vấn. `oracle_gain` là trung bình của phần dương AP thay thế trừ AP mốc. `class_oracle_gain` cho phép chọn một cách đọc cho cả lớp theo AP trung bình lớp. Hai phép tính cần nhãn thật, chỉ giới hạn việc chọn nguyên bảng xếp hạng giữa hai lựa chọn đã có. Không dùng để suy luận. Khoảng tin cậy 95% cho oracle_gain dùng bootstrap ghép cặp theo lớp 10.000 lần với seed 42. Các kiểm tra phụ thuộc lớp và split dùng để phát triển. Kết quả chưa phân biệt được nguyên nhân từ độ phân giải, phân vùng vật thể, ngữ nghĩa hoặc nền.
