# P387 · Giới hạn của thứ tự từ cố định

Hậu kiểm P301 và P302. Khi cho phép mỗi cặp từ trong top 32 nhận một thứ tự cố định biết đáp án, kể cả các thứ tự mâu thuẫn chu trình, trần độ chính xác có trọng số là 95,244% / 90,473% trên toàn tập. Với tên DD ngoài 512, trần là 94,336% / 95,597%, trong khi thứ tự DD đạt 51,082% / 51,013%. Chỉ 50,154% / 57,772% trọng số của nhóm sâu thuộc các cặp xuất hiện hơn một lần. Trần lạc quan do phần lớn cặp hiếm. Chưa bác bỏ được thứ tự cố định bằng giới hạn này. Cần kiểm tra chuyển sang lớp khác. Không suy ra mAP.

Chạy report.py. Không dùng để suy luận, giữ mọi bản trùng. Biến thể buộc hai nửa cùng dấu loại một sketch Ext-2 có tổng trọng số bằng 0. Phân tích chính giữ toàn bộ truy vấn.
