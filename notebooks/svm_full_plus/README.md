# `svm_full_plus.ipynb`: SVM trên HOG + histogram màu HSV + thống kê

Như `svm_hog_color`, thêm khối **plus** gồm thống kê màu (H/S/V) và thống kê gradient (HOG).

```
HOG 1764 ‖ histogram HSV 1728 ‖ plus 34 = 3526 chiều ──► StandardScaler ──► cân bằng khối ──► SVM tuyến tính ──► nhãn
```

## Chạy

**Kaggle**

1. Đã chạy notebook `preprocessing` (output có `manifest.csv`, `images/`, `masks/`).
2. Tạo notebook mới, **File → Import Notebook** → chọn `svm_full_plus.ipynb`.
3. **Settings → Internet = On** (cell đầu clone code `src/` từ GitHub, nhánh `main`). CPU là đủ: SVM của
   scikit-learn không dùng GPU.
4. **Add Input** = output của notebook `preprocessing`; kiểm tra `DATA_DIR` ở mục 1.
5. **Run All**, xong thì **Save Version** để giữ `results.csv`.

**Máy local** (dự phòng khi Kaggle chậm): đặt data ở `outputs/kaggle_preprocessing/banana_preprocessed` (hoặc đặt
biến môi trường `BANANA_DATA_DIR`), mở notebook từ thư mục `notebooks/svm_full_plus/`. Kết quả ở `outputs/svm_full_plus/`; đặc trưng
cache ở `outputs/features/` và dùng chung cho cả 4 notebook SVM.

## Đặc trưng

### HOG (`hog_gray` / `hog_rgb`, 1764 chiều; Dalal & Triggs, 2005)

1. Tô trắng nền ngoài mask (nếu dùng mask), resize ảnh về 128×128.
2. Gradient (độ lớn, hướng) tại mỗi pixel; cell 16×16 → lưới 8×8 cell, mỗi cell histogram 9 hướng (0–180°).
3. Block 2×2 cell, chuẩn hoá L2-Hys; 7×7 block chồng nhau → 7 × 7 × 4 × 9 = **1764 chiều**.

`gray`: HOG trên ảnh xám. `rgb`: mỗi pixel lấy gradient của **kênh màu mạnh nhất**, số chiều vẫn 1764.
HOG mô tả **hình dạng và kết cấu** (viền quả, đốm, vết nhăn), gần như không mang thông tin màu.

### Histogram 3D HSV (`hsv_hist`, 1728 chiều)

Ảnh đổi sang HSV (`cv2.COLOR_RGB2HSV_FULL`): **H** (sắc độ: màu gì), **S** (độ bão hoà: rực hay nhạt), **V** (độ sáng),
cả 3 kênh 0..255. Khác RGB, màu và độ sáng nằm ở các kênh riêng, nên cùng một quả chụp sáng hay tối có H gần như
không đổi. Mỗi kênh chia 12 khoảng (bin H rộng 30°), đếm pixel theo **tổ hợp** (h, s, v) → 12³ = 1728 ô, tổng = 1.
Nhờ đếm theo tổ hợp, vàng sáng (vỏ chín) khác vàng tối (đốm nâu). Chuối xanh → vàng → nâu nên độ chín đọc gần như
trực tiếp từ H. Với mask, chỉ đếm pixel vỏ chuối.

### Khối plus (34 chiều)

- **18 thống kê HSV**: với mỗi kênh H, S, V, 6 thống kê của histogram 256 mức (Gonzalez & Woods): mean, std,
  skewness, energy, smoothness, entropy. Vd. mean H = sắc độ trung bình (xanh hay vàng), std H = vỏ đều màu hay
  loang, skewness V = có "đuôi tối" của đốm nâu.
- **16 thống kê HOG**, tính từ gradient của ảnh xám trong mask đã co 3 pixel (bỏ viền quả):
  9 bin hướng gradient toàn cục (cộng mọi vị trí, có trọng số theo độ lớn) + 6 thống kê độ lớn gradient +
  mật độ cạnh (tỉ lệ pixel có độ lớn gradient > 32). Khác HOG (phụ thuộc vị trí cell), chúng mô tả kết cấu chung
  của vỏ: đốm nâu, vết nhăn làm gradient mạnh và nhiều hướng hơn vỏ trơn.

So `svm_full_plus` với `svm_hog_color` (cùng khối, chỉ thiếu plus) cho biết thống kê đóng góp bao nhiêu.

### Cân bằng khối

Sau `StandardScaler` mỗi cột có thang đo như nhau, nên khối nhiều chiều lấn át khối ít chiều. `BlockWeights` nhân
cột của khối b với `sqrt(D / (k · d_b))` (D = tổng số chiều, k = số khối, d_b = số chiều khối b): mỗi khối đóng góp
ngang nhau, tổng thang đo giữ nguyên.

## Huấn luyện

Giống nhau ở cả 4 notebook SVM, xem mục *Nhánh SVM* trong [`README.md`](../../README.md) gốc: SVM tuyến tính
(`LinearSVC`, hinge loss), `GridSearchCV` chọn `C ∈ {0.0001, 0.001, 0.01, 0.1, 1}` trên 5 fold theo nhóm,
cân bằng khối khi ghép nhiều khối đặc trưng. Mỗi notebook train **cả có mask và không mask** và in bảng so sánh.

Số lần chạy: 8 = 2 cách chia × 2 chế độ HOG × 2 chế độ mask. Tên cấu hình: `linear_<gray|rgb>_<mask|nomask>`, vd. `linear_gray_mask`.

## Kết quả lưu ở `/kaggle/working/svm_full_plus/` (local: `outputs/svm_full_plus/`)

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
