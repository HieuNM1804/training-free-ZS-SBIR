# P236 · Chẩn đoán đường truy hồi qua từ

Mở P236.html ngoại tuyến. scores.csv có 36 dòng mỗi split, gồm 28 cấu hình chính và 8 phép thử về trọng số. Hai split là dữ liệu phát triển. Không dùng TU. Thư mục 0 là Ext-1 và 1 là Ext-2. analysis.zip chứa mã, các tệp tgz lưu bản chạy trên Kaggle. Thư mục linear lưu phép so trọng số. Mã thu thập cần bridge nội bộ và đúng phiên Kaggle. Kết quả được phân tích trên nhãn lớp chứ không đo khớp đúng instance.

Cùng CLIP ViT-B/32 đóng băng, RGB, một sketch mỗi lượt, một từ điển, không thêm dữ liệu hay khử trùng. CLS cố định chỉ làm truy vấn ở block cuối. Khi bỏ CLS, chỉ bỏ đường cộng residual. Khi chỉ lấy patch, đồng thời bỏ residual, bias của value và output cùng MLP cuối, vẫn giữ LayerNorm cuối. Photo giữ nguyên. Logit dùng hệ số 100. Mọi lựa chọn cặp theo nhãn nhằm giải thích sau chấm.

Với q cố định, dot(q,p) = ||q|| ||p|| cos(q,p). Chỉ ||p|| thay đổi giữa các ứng viên. L lấy hướng logit đã trừ trung bình rồi co giãn về chuẩn softmax gốc. L có phần tử âm. So L với S kiểm tra độ nhạy hình học, không đo tỷ lệ lỗi do từng encoder. Trên Ext-1 có 2.080 truy vấn tăng AP@200 nhưng giảm AP toàn gallery khi thay L phía sketch qua dot. Thước đo chuẩn Ext-1 dùng toàn gallery, Ext-2 dùng top 200.

Thử lại trên gallery nhỏ sau khi tính điểm chính, thứ tự sketch A-B-A, B-A, khởi động lại, đổi thứ tự photo và lấy tập con. Sai khác tối đa 2,39e-7, có hai vị trí thay đổi trên Ext-2, không đổi tập top 200 hay AP của ca kiểm tra. Khi phân tích từ chi phối dùng top 1 gốc, một ảnh Ext-2 cách cực đại tính lại 2,91e-8. Xem checks.json, dominance.json, paired.json, link.json, contrast.json, tail.json và shared.json.
