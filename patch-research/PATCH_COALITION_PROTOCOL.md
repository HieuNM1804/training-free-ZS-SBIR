# Các patch còn lại có nhận ra FP ưu tiên sai không?

Theo [hoán vị attention, NAACL 2019](https://aclanthology.org/N19-1357/), đổi 12 trọng số của patch có tổng cao nhất với một patch khác trong sketch. Giữ từng Value, entropy từng head, photo FP và ảnh gốc. Chấm cả 48 cách đổi và FP trên toàn gallery.

47 patch ngoài cặp bỏ phiếu qua Query–Key block cuối. Mỗi head so hai Key. Chỉ đổi theo đa số mạnh nhất, giữ nguyên khi hòa. So với tráo phiếu giữa đích và chỉ nghe hai đầu mút.

Đo cận có nhãn, khả năng phân biệt đổi tốt và xấu, ΔmAP, CI theo lớp. Dừng nếu cận dưới mục tiêu +5 hoặc bỏ phiếu không vượt FP ở một split. Seed 42.
