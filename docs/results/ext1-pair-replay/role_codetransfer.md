# Tên đầu của sketch và photo giữ được bao nhiêu thông tin lớp?

23/12/2026 · Ext‑1 phát triển · `research/source-excluded-kernel` trên `4922e206` · CPU từ kết quả đã lưu. [Thiết kế](role_codetransfer-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_codetransfer_report.py) · [Kết quả](role_codetransfer.txt).

Dùng 14.179 sketch gắn với 2.500 ảnh nguồn, cân đều nguồn. Trừ nền khác lớp khỏi mức trùng mã cùng lớp khác nguồn. Tất cả giá trị nhân 100. Đây là chẩn đoán có nhãn sau suy luận, không phải mAP. B1 dùng đóng góp tuyến tính bên photo, Z dùng 32.875 từ riêng. Không suy rộng sang W₀ hoặc toàn phân bố.

| Hệ và số tên | Sketch–sketch | Photo–photo | Sketch–photo | L [CI 95%] | Phần do độ lớn | Phần còn lại |
|---|---:|---:|---:|---:|---:|---:|
| B1 một |29,98|57,45|31,46|12,25 [8,57, 16,51]|2,21|10,03|
| B1 hai |15,94|25,88|16,76|4,15 [3,16, 5,30]|0,60|3,55|
| Z một |17,19|34,99|15,83|10,26 [7,46, 13,27]|1,56|8,70|
| Z hai |9,22|15,72|7,53|4,94 [3,80, 6,22]|0,43|4,51|

Mã phía photo phân biệt lớp mạnh hơn theo thước đo này. Chênh độ lớn giải thích dưới một phần năm L. Hoán vị ID cùng lúc trên mọi photo giữ nguyên GG nhưng đưa QG về gần 0. Chưa chứng minh một phép đổi tên có thể khôi phục phần còn lại. Sau loại đường chéo, tỷ số chuẩn hóa không nhất thiết là cosine. Kiểm định đổi chỗ chỉ kiểm tra đối xứng vì Q trung bình nhiều sketch còn G là một photo. Khoảng bootstrap theo 25 lớp, 5.000 lượt. Không thay đổi gallery chấm điểm.
