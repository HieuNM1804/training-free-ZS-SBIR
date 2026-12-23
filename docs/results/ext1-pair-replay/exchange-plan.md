# Lỗi có chuyển từ ảnh sai này sang ảnh sai khác?

Đối chứng cho [phân rã chi phí](hub-plan.md), chỉ Ext‑1. Trong mỗi truy vấn, v và w là chi phí theo thứ tự ảnh sai trước và sau can thiệp, G và H là chỉ báo nhóm ở từng vị trí tương ứng. Khi đó mức giảm chi phí nhóm là

$$v^T G-w^T H= (v+w)^T(G-H)/2+(v-w)^T(G+H)/2.$$

Hạng đầu đo phân phối lại chi phí giữa ảnh sai. Tổng trên mọi ảnh sai bằng 0. Hạng sau phân bổ thay đổi AP ròng theo vị trí, không đồng nghĩa với tác động nhân quả của ảnh đó. Đây là chia đối xứng của hai đường thay thế, cùng ý tưởng giá trị Shapley hai biến. Không thay đổi evaluator hay tạo điểm truy hồi. Dùng cùng thứ tự đồng hạng với bảng lỗi gốc và báo sai số tái lập. Đối chứng chính là XX sang XD chuẩn hóa, phụ là XX sang XP. Nhóm 10% giảm lỗi ở 23 lớp khác như trước, báo thêm theo nhóm phân tầng mức khó. Giữ nhận định phần lớn mức tăng tập trung trong nhóm nếu hạng phân bổ AP ròng trừ nửa tổng tăng có cận dưới dương. Nếu chỉ hạng phân phối lại vượt nửa hiệu nhóm thì rút nhận định về phần lớn mức tăng. Bootstrap theo lớp 5.000 lần seed 42, nhóm và gallery cố định.
