# Cổng QuickGELU không có đóng góp độc lập ổn định

[Kế hoạch](ink_gate-plan.md) · [GPU](../../../experiments/ext1_pair_replay/ink_gate.py) · [CPU](../../../experiments/ext1_pair_replay/ink_gate_report.py) · [Dữ liệu](ink_gate.npz) · [Thống kê](ink_gate.txt)

Sketchy Ext‑1 phát triển, nhánh `research/sketch-crossed-readouts` từ e04f01ef40504c31c564b8cfdf6853175ac83488, T4. Sai lệch khi cộng lại biên hai MLP nhỏ hơn 10⁻⁶. Trên 35.852 cặp cùng nguồn, chênh biên lớp ở ô có nét là −0,04665. Theo trung bình hai thứ tự, phần đầu vào là −0,04254, phần cổng −0,00192 [−0,00539, +0,00168]. Chênh cổng trừ đầu vào lần lượt là −0,04055 và +0,12179 theo hai thứ tự. Cùng hiện tượng khi giữ số ô phẳng, hoặc định thứ tự theo CLS. Tách không cần mốc giấy cho phần lẻ −0,09450 và phần chẵn +0,04796. Không thể gán lỗi riêng cho cổng.

Với z₀, g₀ lấy cùng ô giấy, hai đường thay đúng là E[(z−z₀)g₀] và E[z(g−g₀)] hoặc E[z₀(g−g₀)] và E[(z−z₀)g]. Vì vậy nửa hiệu của hai chênh cổng trừ đầu vào cho đúng tương tác E[(z−z₀)(g−g₀)]. Tương tác âm trong chênh cặp vẫn có thể chỉ phản ánh hình dễ có tín hiệu mạnh hơn. Chưa đủ căn cứ tăng trọng số tương tác để cải thiện truy hồi.
