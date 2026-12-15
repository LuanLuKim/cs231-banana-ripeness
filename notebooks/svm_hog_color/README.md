# `svm_hog_color.ipynb`: SVM trên HOG + histogram màu HSV

Kết hợp **hình dạng** (HOG) và **màu** (histogram 3D HSV). So với `svm_hog` và `svm_color` cho biết ghép 2 loại đặc trưng có tốt hơn từng loại riêng không.

```
HOG 1764 ‖ histogram HSV 1728 = 3492 chiều ──► StandardScaler ──► cân bằng khối ──► SVM tuyến tính ──► nhãn
```

## Chạy

1. Đã chạy notebook `preprocessing` (output có `manifest.csv`, `images/`, `masks/`).
2. Tạo notebook mới, **File → Import Notebook** → chọn `svm_hog_color.ipynb`.
3. Không cần Internet; CPU là đủ (SVM của scikit-learn không dùng GPU). Mọi code nằm trong notebook.
4. **Add Input** = output của notebook `preprocessing`; kiểm tra `DATA_DIR` ở mục 1.
5. **Run All**, xong thì **Save Version** để giữ `results.csv`.

## Đặc trưng

### HOG trên ảnh xám (`hog`, 1764 chiều; Dalal & Triggs, 2005)

1. Ảnh 224×224 thu về 128×128 khi đọc (`SVM_SIZE`, dùng chung mọi đặc trưng SVM); tô trắng nền ngoài mask
   (nếu dùng mask), đổi sang **ảnh xám**
   (`cv2.COLOR_RGB2GRAY`: Y = 0.299 R + 0.587 G + 0.114 B).
2. Gradient (độ lớn, hướng) tại mỗi pixel; cell 16×16 → lưới 8×8 cell, mỗi cell histogram 9 hướng (0–180°).
3. Block 2×2 cell, chuẩn hoá L2-Hys; 7×7 block chồng nhau → 7 × 7 × 4 × 9 = **1764 chiều**.

Chỉ dùng ảnh xám, đúng với HOG trong môn học.
HOG mô tả **hình dạng và kết cấu** (viền quả, đốm, vết nhăn), gần như không mang thông tin màu.

### Histogram 3D HSV (`hsv_hist`, 1728 chiều)

Trong [EDA](../../docs/giai_thich_code/01_eda.md#fisher-hsv), `hue_mean` và `green_frac` có điểm F cao hơn
trung bình của từng kênh R, G, B ở cả ba nguồn. Tỷ lệ xanh hữu ích ở giai đoạn đầu, còn tỷ lệ vàng
giúp phân biệt Ripe và Overripe trên BananaImageBD. Vì vậy nhóm thử biểu diễn phân bố màu bằng HSV.

`cv2.COLOR_RGB2HSV_FULL` đưa H (sắc độ), S (độ bão hòa) và V (độ sáng) về thang 0–255.
Mỗi kênh có 12 khoảng. Histogram đếm đồng thời ba giá trị vào 12³ = 1.728 ô, rồi chuẩn hóa tổng bằng 1.
Khi bật mask, chương trình đếm pixel trong vùng do tiền xử lý chọn. Khi tắt mask, cả nền cũng góp vào histogram.
EDA chưa so histogram HSV với RGB cùng số ô hoặc kiểm tra 12 khoảng có tối ưu hay không.

### Cân bằng khối

Sau `StandardScaler` mỗi cột có thang đo như nhau, nên khối nhiều chiều lấn át khối ít chiều. `BlockWeights` nhân
cột của khối b với `sqrt(D / (k · d_b))` (D = tổng số chiều, k = số khối, d_b = số chiều khối b): mỗi khối đóng góp
ngang nhau, tổng thang đo giữ nguyên.

## Huấn luyện

Giống nhau ở cả 3 notebook SVM, xem mục *Nhánh SVM* trong [`README.md`](../../README.md) gốc: SVM tuyến tính
(`LinearSVC`, loss và cách giải mặc định của scikit-learn), `GridSearchCV` chọn `C ∈ {0.0001, 0.001, 0.01, 0.1}` trên 5 fold theo nhóm,
cân bằng khối khi ghép nhiều khối đặc trưng. Mỗi notebook train **cả có mask và không mask** và in bảng so sánh.

Số lần chạy: 4 = 2 cách chia × 2 chế độ mask. Tên cấu hình: `linear_<mask|nomask>`, vd. `linear_mask`.

## Kết quả lưu ở `/kaggle/working/svm_hog_color/`

| File | Nội dung |
|---|---|
| `results.csv` | 1 dòng = (cấu hình, cách chia, tập đánh giá): accuracy, precision / recall / F1 macro, `*_std` (bootstrap 1000 lần), F1 từng lớp, ma trận nhầm lẫn `cm`, `best_params`, `cv_f1`, `n_features`, `n_iter`, `converged`, `best_at_edge`, `fit_seconds`. Notebook `compare` đọc file này. |
| `confusion_best.png` | Ma trận nhầm lẫn của cấu hình tốt nhất theo val (test và external) |
| `hog_examples.png` | Ảnh đã tô trắng nền và ảnh HOG tương ứng của mỗi lớp |

## Công trình liên quan (cách làm tương tự)

Các bài báo về phân loại độ chín chuối có cách làm tương tự notebook này. Ghi lại để đối chiếu và trích dẫn trong báo cáo (phần *công trình liên quan*).

| Bài báo | Giống | Khác |
|---|---|---|
| Zhuang et al. (2019) | Dùng **HOG** mô tả hình dạng cục bộ của quả chuối, so sánh nhiều bộ phân loại trong đó có **SVM** | Ghép HOG với đặc trưng màu và kết cấu; ảnh chụp trong điều kiện kiểm soát |
| Zhu & Spachos (2021) | SVM trên đặc trưng thủ công (màu + kết cấu) | Không dùng HOG; thêm YOLOv3 |

- Zhuang, J., Hou, C., Tang, Y., He, Y., Guo, Q., Miao, A., Zhong, Z., & Luo, S. (2019). Assessment of external properties for identifying banana fruit maturity stages using optical imaging techniques. *Sensors*, 19(13), 2910. doi:10.3390/s19132910
- Zhu, L., & Spachos, P. (2021). Support vector machine and YOLO for a mobile food grading system. *Internet of Things*, 100359. doi:10.1016/j.iot.2021.100359 (arXiv:2101.01418)
- Baglat, P., Hayat, A., Mendonça, F., Gupta, A., Mostafa, S. S., & Morgado-Dias, F. (2023). Non-destructive banana ripeness detection using shallow and deep learning: A systematic review. *Sensors*, 23(2), 738. doi:10.3390/s23020738

## Tham khảo

- Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR 2005*, 886–893.
- scikit-image: [`skimage.feature.hog`](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.hog)
  và ví dụ [Histogram of Oriented Gradients](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html).
- scikit-learn: [`SVC`](https://scikit-learn.org/stable/modules/svm.html),
  [`GridSearchCV`](https://scikit-learn.org/stable/modules/grid_search.html).
