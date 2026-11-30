# Bằng chứng từ miền đối diện chưa vượt đối chứng danh từ

Chẩn đoán từng lần gộp FINCH trên toàn bộ ảnh, không phải method retrieval. Tín hiệu là mutual information chuẩn hóa giữa nhóm con và nhóm ở miền đối diện được semantic chọn. Đối chứng dùng danh từ top1 và hoán vị witness. Nhãn chỉ đo mức thông tin lớp bị mất sau khi gộp.

| Tầng gộp đầu | Sketch: ΔAUROC cross−noun | Photo: ΔAUROC cross−noun |
|---|---:|---:|
| Ext-1 | +0,19 [−3,46; +3,67] | −0,11 [−4,09; +4,18] |
| Ext-2 | +2,51 [−3,45; +8,78] | +2,16 [−1,23; +5,23] |
| TU-Berlin | +5,98 [−4,06; +16,24] | +1,33 [−1,54; +4,27] |

Đơn vị điểm phần trăm AUROC. Khoảng 95% từ 2.000 bootstrap phân tầng theo good/bad merge, có điều kiện trên các merge đã quan sát; không mô hình hóa phụ thuộc giữa merge. Mọi khoảng chứa 0. Không kết luận hai tín hiệu tương đương, nhưng chưa có bằng chứng đủ mạnh về lợi ích riêng của miền đối diện.

Các tầng sâu có ít merge, nhiều tầng chỉ chứa bad merge nên AUROC không xác định; báo cáo lưu null thay vì gán điểm. Cross-domain witness tốt hơn hoán vị nhưng thường chỉ gần danh từ CLIP. Không phát triển điểm này thành gate mới và không ghép vào FINCH để gọi là contribution.

Kaggle offline hai T4, không gradient/training. Công thức information khớp sklearn mutual_info_score với sai lệch tối đa 4,997e-16; fixture identical/independent/constant đúng; hash nguồn khớp manifest. Lưu toàn bộ per-merge rows và mọi tầng trong artifact.

[Protocol](CROSS_DOMAIN_MERGE_PROTOCOL.md) · [Kiểm chứng](results/cross-domain-merge/remote-snapshot/verification.json). SHA-256 archive: `d175a5beb1b552ce22c42d55c8371ed95cdae2e58a2b50055cf75eca1699a95f`.
