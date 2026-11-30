# Từ điển công khai lớn: phục hồi một số lớp, làm giảm các lớp khác

Đối chứng novelty thấp, không phải method mới. Toàn bộ 20.558 tên ASCII của Open Images V7 được dùng cố định, không chọn bằng tên lớp đích. 373 tên ngoài ASCII bị loại do giới hạn tokenizer đã phục hồi; danh sách lưu trong metadata. Cả 601 từ cũ thuộc danh mục này, nên public và union chỉ khác thứ tự cột; chênh số dưới 0,0002 điểm là sai số tính toán.

Pilot 768 query mỗi benchmark, toàn gallery, Kaggle offline hai T4, CLIP B/32 đóng băng, không gradient/training.

| Điều kiện | Ext-1 mAP | Ext-2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| 601 từ | 74,054 | 74,645 | 72,019 |
| 601 từ + donor64 | 79,160 | 78,021 | 76,666 |
| Public 20.558 từ | 75,872 | 74,114 | 72,761 |
| Public + donor64 | 80,860 | 76,516 | 78,659 |

Từ điển lớn khôi phục phần lớn lợi ích ở volcano/windmill/bell và church/mermaid từng xuất hiện trong chẩn đoán tên lớp. Tuy nhiên, AP trung bình theo lớp giảm ở songbird −20,03, helicopter −15,49, butterfly TU −26,25 và house TU −16,16. Lợi ích độ phủ bị triệt tiêu bởi lỗi mới. Phép đo chưa xác định nhân quả do cạnh tranh từ ngữ; cần chẩn đoán trực tiếp trước khi kết luận.

Không đạt tăng 4–5 điểm ổn định. Không mở full run hoặc coi mở rộng từ điển là contribution. Nhánh cũ shared-concept-likelihood đã dùng danh mục lớn với prompt và prior khác; kết quả này chỉ cô lập việc đổi dictionary dưới baseline hiện tại.

Mọi AP/precision đã replay độc lập; hash source, bank và tham số trước/sau khớp. [Protocol](PUBLIC_VOCABULARY_PROTOCOL.md), [hiệu ứng từng lớp](results/public-vocabulary/remote-snapshot/class-effect.json). Archive SHA-256: `602317686609df43dbb71b2fd5221bfecc956ce507a255f25ef454aba0033945`.
