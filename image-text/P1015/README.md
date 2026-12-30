# P1015 · Chuyển một head từ N49 sang F49

Mỗi sketch chọn tối đa một trong 12 head ở block cuối đổi query tự nhiên thành query từ tiền tố cố định. Các head còn lại, value, MLP, F49 phía photo, từ điển và beta 90 giữ nguyên. Từng sketch RGB sau khóa, 1.000 / 840 truy vấn P930, đủ gallery. Cột ngẫu nhiên là kỳ vọng chính xác qua 12 lựa chọn. Cột tốt nhất dùng đáp án khi hậu kiểm, cho phép giữ nguyên. Không có quy tắc suy luận biết đáp án.

|Tập|P376|DD|Ngẫu nhiên|Tốt nhất có nhãn|Δ và CI lớp 95%|T4 giây|
|---|---:|---:|---:|---:|---:|---:|
|Ext-1 @all|76.2383|76.4229|76.2440|78.0889|1.8505 [1.565, 2.162]|184.76|
|Ext-2 @200|74.8097|74.5080|74.7710|77.7305|2.9208 [2.125, 3.822]|139.23|

Loại theo [đăng ký](plan.md). Cả hai mức tốt nhất trên mẫu đều dưới 80. Không suy ra cận cho thay đổi nhiều head hoặc toàn tập. P405 đổi đồng thời thứ tự patch, P626 xóa head. Đây là chẩn đoán. Kiểm P376 và DD lệch tối đa 2,4e-7 AP. Vòng đầu lỗi trước suy luận, dùng p1015b.py, report1015.py và [bảng kết quả hai cutoff](effects1015.csv). Bootstrap ghép lớp 10.000 lần seed 42.
