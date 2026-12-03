# Số liệu cho báo cáo (sinh tự động bởi run_all.py)

## Cấu hình máy và phần mềm

- CPU: AMD Ryzen 7 6800H with Radeon Graphics (8 nhân / 16 luồng)
- RAM: 15.2 GB
- Hệ điều hành: Windows-11-10.0.26300-SP0
- Python: 3.13.15
- NumPy: 2.5.4
- OpenCV: 4.10.0
- Matplotlib: 3.11.2
- scikit-image: 0.26.0
- Số luồng OpenCV (cv2.getNumThreads): 16
- Đo thời gian: trung bình 10 lần, bỏ 1 lần warm-up (time.perf_counter).

## Hình 6

- Thời gian tìm góc 3.25 ms, nắn chỉnh 2.00 ms.

## Hinh2

- up_psnr.INTER_NEAREST: 25.17
- up_psnr.INTER_LINEAR: 25.68
- up_psnr.INTER_CUBIC: 26.38
- up_psnr.INTER_LANCZOS4: 26.45
- up_psnr.INTER_AREA: 25.17
- alias_psnr.INTER_NEAREST: 20.24
- alias_psnr.INTER_LINEAR: 22.54
- alias_psnr.INTER_CUBIC: 20.71
- alias_psnr.INTER_LANCZOS4: 20.63
- alias_psnr.INTER_AREA: 28.84
- small_size: (128, 128)
- zoom_box: (200, 100, 128, 128)

## Hinh3

- size: (600, 400)
- kept_shift: 70.83
- kept_keep.30.0: 81.95
- kept_keep.45.0: 77.91
- kept_keep.90.0: 66.67
- sizes_expand.30.0: (720, 647)
- sizes_expand.45.0: (708, 708)
- sizes_expand.90.0: (400, 600)

## Hinh4

- point_err: 2.842e-14
- det: 0.7382

## Hinh5

- point_err: 1.137e-13
- edge_ratio: 1.993

## Hinh6

- corner_err: 0.5
- psnr_auto: 19.09
- psnr_true: 20.33
- t_rectify_ms: 1.996
- t_detect_ms: 3.249
- photo_size: (1280, 960)
- out_size: (600, 777)
- real: [{'file': 'doc_real1.jpg', 'found': True}, {'file': 'doc_real2.jpg', 'found': False}]

## Sai số ma trận (200 trường hợp ngẫu nhiên)

- xoay: tuyệt đối 0.00e+00, tương đối 0.00e+00, chiếu lại tự tính 0.00e+00 px, OpenCV 0.00e+00 px
- affine: tuyệt đối 1.14e-13, tương đối 3.27e-16, chiếu lại tự tính 3.41e-13 px, OpenCV 2.27e-13 px
- homography: tuyệt đối 1.81e-01, tương đối 6.93e-06, chiếu lại tự tính 5.68e-13 px, OpenCV 4.05e-05 px
