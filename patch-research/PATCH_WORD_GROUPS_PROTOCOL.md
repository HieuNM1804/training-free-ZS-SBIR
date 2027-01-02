# Ô thắng nhờ nhóm từ hay nhờ có 49 lượt chọn?

[Phiếu FP](PATCH_WORD_PAIRS_RESULTS.md) thất bại. Theo [phép hoán vị từng chiều tại ICML](https://proceedings.mlr.press/v80/kim18b/kim18b.pdf), tráo độc lập 49 xác suất của từng từ giữa các ô của một sketch. Giữ nguyên toàn bộ giá trị từng từ, photo B và 49 lựa chọn. Đối chứng tráo nguyên ô và tráo theo [hai nửa từ điển](PATCH_VOCABULARY_HALVES_RESULTS.md). Seed 42. Tổng từng ô có thể đổi, chuẩn hóa không đổi hạng.

Dùng nhãn chọn ô trên A, chấm B rồi đảo vai. So [gốc](ORACLE_PATCH_TEXT_RESULTS.md), chọn đều và nhóm cả hai dưới 50. Ưu tiên cấu trúc nhóm nếu gốc hơn tráo độc lập ≥5 điểm với CI95 dương cả hai split. Nếu thiếu, xem lại vai trò độ phủ. Chỉ hậu kiểm.
