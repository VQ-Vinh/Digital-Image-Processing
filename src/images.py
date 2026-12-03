"""Nạp ảnh thử: ảnh của skimage.data và ảnh tải từ Internet trong data/nguon/ (nguồn: data/NGUON_ANH.md)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from skimage import data as skdata

from src.config import DATA_DIR, SEED, SIZE_LARGE, SIZE_SMALL

SRC_DIR: Path = DATA_DIR / "nguon"
CHESSBOARD_FILE: Path = SRC_DIR / "chessboard.png"     # OpenCV samples/data/chessboard.png
BRICKS_FILE: Path = SRC_DIR / "bricks.jpg"             # Wikimedia Commons: Moire pattern of bricks.jpg
TYPESCRIPT_FILE: Path = SRC_DIR / "typescript.jpg"     # Wikimedia Commons: Edited Typescript (page 1)
TABLE_FILE: Path = SRC_DIR / "table.jpg"               # Wikimedia Commons: Weatherworn top of wooden table.jpg
BRICKS_XY: tuple[int, int] = (110, 0)                  # góc trên trái vùng cắt 512×512: chỉ có tường gạch
TEXT_XY: tuple[int, int] = (256, 1696)                 # vùng 512×512 nhiều chữ nhất của trang đánh máy

# Ảnh tài liệu chụp nghiêng ghép: trang đánh máy (tỉ lệ thư Mỹ 1 : 1.294) dán lên ảnh mặt bàn.
DOC_SIZE: tuple[int, int] = (600, 777)
DOC_CANVAS: tuple[int, int] = (1280, 960)
# Góc TL, TR, BR, BL: mép trên xa máy ảnh nên ngắn hơn mép dưới, trang hơi xoay.
DOC_CORNERS: np.ndarray = np.array([[420, 90], [900, 140], [980, 880], [400, 850]], dtype=np.float64)
DOC_NOISE_SIGMA: float = 3.0
DOC_JPEG_QUALITY: int = 92


def to_gray(img: np.ndarray) -> np.ndarray:
    """Chuyển ảnh RGB sang ảnh xám uint8 (giữ nguyên nếu đã là ảnh xám)."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def load_camera() -> np.ndarray:
    """Ảnh 'camera' (xám, 512x512) của skimage."""
    return skdata.camera()


def load_astronaut() -> np.ndarray:
    """Ảnh 'astronaut' (RGB, 512x512) của skimage."""
    return skdata.astronaut()


def load_coffee() -> np.ndarray:
    """Ảnh 'coffee' (RGB, 600x400) của skimage."""
    return skdata.coffee()


def make_large(img: np.ndarray, size: tuple[int, int] = SIZE_LARGE) -> np.ndarray:
    """Phóng ảnh về kích thước lớn (mặc định 1920x1080) bằng INTER_LANCZOS4."""
    return cv2.resize(img, size, interpolation=cv2.INTER_LANCZOS4)


def _crop(img: np.ndarray, xy: tuple[int, int], size: tuple[int, int] = SIZE_SMALL) -> np.ndarray:
    """Cắt vùng size = (rộng, cao) có góc trên trái xy = (x, y)."""
    (x, y), (w, h) = xy, size
    return img[y:y + h, x:x + w]


def load_checkerboard(size: tuple[int, int] = SIZE_SMALL) -> np.ndarray:
    """Bàn cờ của OpenCV (chessboard.png): cắt phần vuông của bàn cờ rồi thu về size bằng INTER_AREA."""
    img = to_gray(read_rgb(CHESSBOARD_FILE))
    ys, xs = np.nonzero(img < 128)
    side = min(xs.max() - xs.min(), ys.max() - ys.min()) + 1
    square = img[ys.min():ys.min() + side, xs.min():xs.min() + side]
    return cv2.resize(square, size, interpolation=cv2.INTER_AREA)


def load_bricks() -> np.ndarray:
    """Ảnh xám 512×512 cắt từ ảnh tường gạch gây moiré khi thu nhỏ (bài Aliasing, Wikipedia)."""
    return _crop(to_gray(read_rgb(BRICKS_FILE)), BRICKS_XY)


def load_text_image() -> np.ndarray:
    """Ảnh xám 512×512 cắt từ trang đánh máy scan: nét chữ mảnh, dễ thấy răng cưa khi thu nhỏ."""
    return _crop(to_gray(read_rgb(TYPESCRIPT_FILE)), TEXT_XY)


def _load_flat_document(size: tuple[int, int]) -> np.ndarray:
    """Trang tài liệu phẳng (RGB): trang đánh máy scan thu về size."""
    return cv2.resize(read_rgb(TYPESCRIPT_FILE), size, interpolation=cv2.INTER_AREA)


def _load_background(size: tuple[int, int]) -> np.ndarray:
    """Nền mặt bàn (RGB): ảnh mặt bàn gỗ phóng/thu cho phủ kín size rồi cắt giữa, tối dần sang phải."""
    w, h = size
    img = read_rgb(TABLE_FILE)
    k = max(w / img.shape[1], h / img.shape[0])
    img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    bg = img[y0:y0 + h, x0:x0 + w].astype(np.float32)
    xx = np.linspace(1.0, 0.75, w, dtype=np.float32)
    return np.clip(bg * xx[None, :, None], 0, 255).astype(np.uint8)


@dataclass
class SyntheticDocument:
    """Ảnh tài liệu chụp nghiêng ghép từ ảnh thật, cùng dữ liệu đúng (ground truth)."""

    photo: np.ndarray        # ảnh "chụp nghiêng" (RGB)
    flat: np.ndarray         # trang tài liệu phẳng ban đầu (RGB)
    corners: np.ndarray      # 4 góc thật trong ảnh chụp: TL, TR, BR, BL


def make_synthetic_document(seed: int = SEED) -> SyntheticDocument:
    """Tạo ảnh 'tài liệu chụp nghiêng' bằng warpPerspective trang phẳng lên nền bàn."""
    rng = np.random.default_rng(seed)
    flat = _load_flat_document(DOC_SIZE)
    w, h = DOC_SIZE
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    hmat = cv2.getPerspectiveTransform(src, np.float32(DOC_CORNERS))
    photo = _load_background(DOC_CANVAS)
    cv2.warpPerspective(flat, hmat, DOC_CANVAS, dst=photo, flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_TRANSPARENT)
    shade = np.linspace(1.0, 0.85, DOC_CANVAS[1], dtype=np.float32)[:, None, None]
    noisy = photo.astype(np.float32) * shade + rng.normal(0, DOC_NOISE_SIGMA, photo.shape)
    photo = np.clip(np.round(noisy), 0, 255).astype(np.uint8)
    return SyntheticDocument(photo=photo, flat=flat, corners=DOC_CORNERS.copy())


def save_rgb(path: Path, img: np.ndarray, jpeg_quality: int = DOC_JPEG_QUALITY) -> None:
    """Ghi ảnh RGB/xám ra file (cv2.imwrite cần thứ tự BGR)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])


def read_rgb(path: str | Path) -> np.ndarray:
    """Đọc ảnh từ file, trả về RGB (hoặc xám nếu file là ảnh xám)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = img[..., :3]
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_data_files(data_dir: Path = DATA_DIR) -> list[Path]:
    """Ghi toàn bộ ảnh thử vào data/ để demo dùng lại. Trả về danh sách file."""
    files = {
        "camera.png": load_camera(),
        "astronaut.png": load_astronaut(),
        "coffee.png": load_coffee(),
        "coffee_1920x1080.png": make_large(load_coffee()),
        "checkerboard.png": load_checkerboard(),
        "bricks.png": load_bricks(),
        "text.png": load_text_image(),
        "doc.jpg": make_synthetic_document().photo,
    }
    paths = []
    for name, img in files.items():
        path = data_dir / name
        save_rgb(path, img)
        paths.append(path)
    return paths
