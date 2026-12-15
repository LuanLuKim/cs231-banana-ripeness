# Đọc kết quả EDA

[Notebook EDA](../eda.ipynb) chạy với `MODE = 'all'` trên 6.275 ảnh. [Bảng tổng hợp](so_sanh_dataset.csv) và [báo cáo văn bản](so_sanh_dataset.txt) ghi kết quả ngày 13/12/2026. Xem [giải thích từng ô](../../docs/giai_thich_code/01_eda.md) để tra mã và công thức.

## Chọn bảng theo câu hỏi

| Câu hỏi | Tệp cần đọc | Đơn vị đếm |
|---|---|---|
| Mỗi nguồn có bao nhiêu ảnh? | [BananaID](BananaID/class_counts.csv), [BananaImageBD](BananaImageBD/class_counts.csv), [GitHub](BananaRipeness_GitHub/class_counts.csv) | Ảnh theo nhãn và tập gốc. `all` là nguồn chưa chia sẵn |
| Đặc trưng nào phân biệt nhãn rõ nhất trong mỗi nguồn? | [BananaID](BananaID/feature_separability.csv), [BananaImageBD](BananaImageBD/feature_separability.csv), [GitHub](BananaRipeness_GitHub/feature_separability.csv) | Điểm F của ANOVA một yếu tố, tính trên các ảnh đủ đặc trưng |
| Hai nguồn có ảnh gần nhau không? | [Tổng hợp](BananaID/cross_dataset_overlap.csv) và [từng cặp](BananaID/cross_dataset_pairs.csv) | Cặp dHash-64/Pillow ≤ 6 bit. Ba thư mục nguồn lưu cùng bảng chéo, chỉ đọc một bản |
| Vì sao chọn pHash-256? | [Sáu hash](hash_compare/hash_summary.csv) và [recall theo phép biến đổi](hash_compare/hash_recall_by_transform.csv) | FPR trên 20.000 lượt đối chứng tại ngưỡng riêng của mỗi hash |
| Ngưỡng nào được dùng khi lọc và chia tập? | [Recall và FPR](hash_compare/phash256_operating_thresholds.csv), [theo phép biến đổi](hash_compare/phash256_recall_by_threshold.csv), [trên ảnh thật](hash_compare/phash256_real_sweep.csv) | 2.800 bản sao mô phỏng, 20.000 lượt đối chứng và cặp ảnh thật khác MD5 |
| Các quy tắc dHash cũ hoạt động ra sao? | [Quy tắc cũ](hash_compare/hash_rules.csv) và [cặp ảnh thật](hash_compare/hash_real_pairs.csv) | Bảng cặp thật này tính cả 13 cặp cùng MD5 |

## Những con số dễ nhầm

- **6.275 ảnh hợp lệ, 6.274 ảnh đủ đặc trưng.** BananaImageBD có một ảnh thiếu `hue_mean`. Việc loại dòng thiếu chỉ áp dụng khi tính ANOVA. Lần [tiền xử lý](../preprocessing.ipynb) cũng đọc 6.274 ảnh vì quét được ít hơn một ảnh ở nguồn GitHub. Sau lọc còn 6.082 ảnh.
- **888, 481 và 2.920** là số thành phần liên thông dHash-64 của từng nguồn, kể cả ảnh đứng riêng. Các nhãn tự động như `unique sau dedup`, “ảnh thực sự khác nhau” và “dùng được” trong TXT, log và biểu đồ chỉ mô tả quy tắc khảo sát này. Một nhóm có thể chứa nhiều quả khác nhau.
- **109 cặp chéo** gồm 91 cặp BananaID–BananaImageBD và 18 cặp BananaImageBD–GitHub. Không có MD5 hay dHash khớp hoàn toàn giữa hai nguồn. Ô 25 dùng OpenCV cho dHash-64 và đếm 301 cặp chéo ở cùng ngưỡng. Cách chuyển xám và thu nhỏ khác với Pillow ở ô 9.
- **78 bit** là ngưỡng so sánh của pHash-256. Tại mục tiêu recall 95%, pHash-256 báo nhầm ít nhất (48/20.000), còn pHash-64 có AUC cao nhất (0,9995). [Lý do chọn và giới hạn](../../docs/giai_thich_code/01_eda.md#chon-hash).
- **10 và 24 bit** lần lượt dùng để lọc cụm cùng nhãn và gom nhóm trước khi chia tập. Ở 78 bit, 11.491 cặp trong `hash_real_pairs.csv` còn 11.478 cặp khi bỏ các cặp cùng MD5 trong `phash256_real_sweep.csv`. Số cặp không cho biết số ảnh bị loại.

## Khi chạy lại

Gắn hai bộ Kaggle trong ô 3. Với nguồn GitHub, bật Internet để tải hoặc đặt `dir` trỏ vào thư mục `Real Dataset` có sẵn. Chạy toàn bộ với `MODE = 'all'` để mục 10 dùng đồng thời ba nguồn. Mục 6 có thể đọc lại [vân tay đã lưu](fingerprints/), còn mục 10 chỉ lấy các nguồn trong `RES` của lần chạy hiện tại.

Notebook ghi vào `/kaggle/working` trên Kaggle. Đường dẫn trong CSV trỏ đến môi trường đó. Tải các bảng tổng hợp và thư mục kết quả về cùng một lần chạy để cập nhật thư mục này. Giữ ảnh gốc và thư mục tải tạm `github_data` ở ngoài kho mã.
