# Từ có thay được photo khi đánh giá patch?

Hậu kiểm [50 lựa chọn](PATCH_OBJECTIVE_RESULTS.md) với 32.875 từ cố định. Tính AUC của tên thật trước các từ khác, tức hạng tên ở từng patch. Chọn hạng tốt nhất, hòa ưu tiên FP rồi ID nhỏ. Không ánh xạ được tên thì giữ FP.

Chấm trên hai nửa như trước. So AUC photo, tên trừ tâm, tên thô, hoán vị tên seed 42 và phá hòa theo biên trừ tâm. Tách nhóm có tên, cả hai AP dưới 50, và hai nhóm trượt top 200 lệch nhau. Chỉ đi tiếp nếu AUC từ tăng ≥5 so FP và kém AUC photo ≤3 ở cả hai split trên nhóm có tên. Tên chỉ dùng để đánh giá. [Đối chứng từ cũ](FP_WORD_PROBE_RESULTS.md).
