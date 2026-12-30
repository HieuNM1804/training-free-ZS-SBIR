# P1063 · Giao của các lỗi ở ViT-B/32

Đọc AP đã lưu của [P1052](../P1052), [P1054](../P1054), [V114](https://github.com/HieuNM1804/training-free-ZS-SBIR-visual2-evidence/tree/main/ket-qua/visual-2/V114). Chạy `python audit.py --v114 <thư_mục_V114/full1>`. Đối chiếu dấu vân tay hai danh sách ảnh, thứ tự, nhãn, SHA và sai khác AP khi tái lập CLIP. Báo điểm trên thang 100. Ext‑1 dùng AP toàn gallery, Ext‑2 dùng AP@200. Cả hai là tập phát triển.

| Chẩn đoán | Ext‑1 | Ext‑2 |
|---|---:|---:|
| Số truy vấn có AP dưới 50 với cả 10 cách đọc V114 và 25 cấu hình qua từ P1054 | 1.982 / 14.179 | 1.660 / 12.694 |
| Tỷ trọng trong tổng 100 − AP của P376 | 50,39% | 49,46% |
| P376 trên nhóm này | 15,08 | 6,66 |
| Tốt nhất theo từng truy vấn trong 35 cấu hình, trên nhóm này | 23,60 | 21,86 |
| Tốt nhất theo từng truy vấn giữa FP và P376, toàn tập | 77,77 | 78,45 |

Ngay cả khi biết AP từng sketch, chỉ chọn một trong hai kết quả FP và P376 vẫn không đủ 80. Cận chỉ áp dụng cho phép chọn giữa hai bảng xếp hạng nguyên vẹn. Không giới hạn một cách biểu diễn mới. Nhóm khó do chính AP xác định nên không dùng để chọn đường suy luận hay kết luận hai nhánh cùng nguyên nhân. Xem [bảng](summary.csv) với các ngưỡng 40, 50 và 60. Không chạy mô hình mới trong P1063.
