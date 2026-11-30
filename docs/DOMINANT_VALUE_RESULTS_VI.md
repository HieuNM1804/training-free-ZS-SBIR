# Ngắt value message của token chi phối chưa giúp retrieval

Chẩn đoán nhân quả lấy động lực từ CalibCLIP, không tái lập CVE và không phải contribution mới. Can thiệp tại block visual cuối: giữ nguyên attention, ngắt đúng một message value đi vào CLS rồi chạy MLP và projection đóng băng. Không gradient/training; toàn bộ thực nghiệm trên Kaggle offline hai T4.

| Pilot768, đầy đủ gallery | Ext-1 mAP | Ext-2 mAP@200 |
|---|---:|---:|
| Semantic cache | 74,054 | 74,645 |
| Native recomputation | 74,054 | 74,645 |
| Ngắt patch attention cao nhất | 73,029 | 73,497 |
| Ngắt patch attention cao, relevance thấp | 73,206 | 74,079 |
| Dịch chỉ số patch17 vị trí | 74,034 | 74,660 |
| Patch relevance cao có norm gần nhất | 73,794 | 74,247 |

Điều kiện chính giảm −0,848/−0,566 điểm; không có bằng chứng giúp retrieval. Dừng giả thuyết loại message ở block cuối trong cấu hình này, không mở sweep layer, số patch hoặc attenuation. Kết quả không phủ định toàn bộ CalibCLIP, các checkpoint khác hoặc mọi vai trò của token chi phối.

Đối chứng norm gần nhất chưa thật sự cân bằng: tỷ lệ norm đối chứng/chính có trung vị khoảng0,49–0,51, với phân vị5% khoảng0,10–0,11. Vì vậy không quy toàn bộ chênh lệch giữa hai phép loại token cho relevance. Chỉ số dịch17 vị trí kiểm tra độ đặc hiệu vị trí nhưng không giữ attention hoặc norm giống nhau.

Manual message summation khớp native image feature dưới2,441e-7; phép zero value riêng trong từng head khớp phép trừ message dưới1,789e-7. Replay cache feature khác dưới1,148e-6; mAP Ext-2 lệch tối đa0,000246 điểm giữa native và cache do số học. Metric được tính lại độc lập cho mỗi hàng, ngưỡng2e-6 không thay đổi. Hash CLIP trước/sau và source manifest khớp.

Artifact chứa code, log, query IDs, AP từng query, chỉ số token, attention và norm. Feature tensors lớn giữ ở Kaggle, hash được lưu và có thể tái tạo. [Protocol](DOMINANT_VALUE_PROTOCOL.md) · [Verification](results/dominant-value/remote-snapshot/verification.json). SHA-256 archive: `4a6b247031d433fb7fe60779e6d4fefc323365541db9c3fe259dfd95f80b014c`.
