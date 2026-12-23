# Tách nội dung và hình dạng phân bố ở đầu đọc fixed-prefix

[Kế hoạch trước khi đo](redraw_sort-plan.md) · [GPU](../../../experiments/ext1_pair_replay/redraw_sort.py) · [Số liệu](redraw_sort.npz) · [Tái lập CPU](../../../experiments/ext1_pair_replay/redraw_sort_report.py) · [Thống kê](redraw_sort.txt)

Sketchy Ext‑1, Tesla T4, `research/redraw-routing-factorial` gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. Hoán đổi trong 10.360 cặp có một bản vẽ có từ được ít nhất một photo cùng lớp đặt đầu và một bản còn lại thiếu từ như vậy. W0 và nhãn chỉ xác định đối tượng chẩn đoán. Mỗi nguồn trong 1.501 nguồn có trọng số bằng nhau. Sai số vector tối đa 1,36 × 10⁻⁷, sai số AP tối đa 0,00154 điểm. Bootstrap 25 lớp với gallery cố định, 5.000 lần, seed 42.

| Phần của chênh lệch AP | Điểm [95%] | Khoảng của bốn hiệu ứng biên | Cùng số ô phẳng |
|---|---:|---:|---:|
| Trung bình value U | 11,33 [9,04, 14,24] | 2,38–20,35 | 11,44 |
| Value đã trừ trung bình theo thứ tự ưu tiên R | 25,51 [21,31, 30,20] | 16,78–34,76 | 26,08 |
| Dãy trọng số đã xếp A | 0,67 [0,45, 0,90] | 0,37–1,23 | 0,80 |
| Tổng | 37,51 [31,47, 44,38] | | 38,32 |

R chiếm 68,0% và vượt nửa chênh lệch 6,76 [5,29, 8,67] điểm. Vẫn vượt nửa chênh lệch trên 634 cặp từ 485 nguồn có cùng số ô phẳng. Dừng hướng hiệu chỉnh riêng độ tập trung. Phải tách giá trị patch khỏi thứ tự mà head chọn trước khi kết luận. Hoán đổi có thể sinh trạng thái lai. Đây là chênh lệch trên các cặp được chọn, không phải mức tăng retrieval triển khai được.
