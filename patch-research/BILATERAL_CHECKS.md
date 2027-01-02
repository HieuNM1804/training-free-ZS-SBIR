# Đo trên cặp liền hạng

Mỗi sketch cần có cả trường hợp FP đúng đứng trước và đứng sau ảnh sai trong dải xét. Lấy trung bình từng chiều trước khi gộp. Mỗi sketch một phiếu. Báo số bị loại. Ảnh đúng và sai có thể xuất hiện lại.

Ở từng ảnh, đếm phiếu từ 49 patch phía đối diện. Tính mức giảm cosine FP khi bỏ một patch khỏi phép gộp cuối. So nhóm nhiều phiếu nhất với trung bình 49 vị trí, attention lớn nhất và nhóm hai phía chọn nhau. Hòa lấy trung bình. Đo thêm độ tập trung, số vị trí và ảnh hưởng của trừ trung bình hàng/cột. Đây là chẩn đoán hậu kiểm.
