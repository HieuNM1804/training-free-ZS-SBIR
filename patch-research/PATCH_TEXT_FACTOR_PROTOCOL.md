# Patch thắng qua text thay đổi phần nào của Q?

[Oracle](ORACLE_PATCH_TEXT_RESULTS.md) chọn ô có AP text cao nhất trên A, đọc B rồi đảo vai. So với Q của P376, cùng photo B. [P496](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P496/README.md) tách thứ tự và khối lượng. Ở đây đổi chỗ hai từ đứng đầu để đưa phân bố patch về cùng từ đầu với Q.

Đo đủ tám tổ hợp của đổi từ đầu, đổi thứ tự các từ còn lại và đổi dãy xác suất đã sắp. Phân rã ΔAP theo [Shapley](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html). So cả khi giữ nguyên từ đầu. Chỉ ưu tiên phần còn lại nếu giữ từ đầu vẫn hơn Q ≥5 cả hai split, CI95 dương. Kiểm tra riêng nhóm cả hai dưới 50 và top ba ô. [Điều kiện](GOAL.md).
