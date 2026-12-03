"""Sinh results/report_numbers.md: cấu hình máy và số liệu thô của từng hình (lấy từ dict kết quả)."""
from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import psutil
import skimage

from src.config import BENCH_REPEAT, BENCH_WARMUP, REPORT_NUMBERS_PATH

BYTES_PER_GB: float = 1024 ** 3


def cpu_name() -> str:
    """Tên CPU theo hệ điều hành (registry Windows, /proc/cpuinfo Linux, sysctl macOS)."""
    system = platform.system()
    try:
        if system == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if system == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "không xác định"


def system_info() -> dict[str, str]:
    """Cấu hình máy và phiên bản thư viện."""
    return {
        "CPU": f"{cpu_name()} ({psutil.cpu_count(logical=False)} nhân / {psutil.cpu_count()} luồng)",
        "RAM": f"{psutil.virtual_memory().total / BYTES_PER_GB:.1f} GB",
        "Hệ điều hành": platform.platform(),
        "Python": sys.version.split()[0],
        "NumPy": np.__version__,
        "OpenCV": cv2.__version__,
        "Matplotlib": matplotlib.__version__,
        "scikit-image": skimage.__version__,
        "Số luồng OpenCV (cv2.getNumThreads)": str(cv2.getNumThreads()),
    }


def _numbers(d: dict[str, Any], prefix: str = "") -> list[str]:
    """Liệt kê mọi giá trị số / kích thước trong dict kết quả (đệ quy), bỏ đường dẫn và ảnh."""
    out = []
    for k, v in d.items():
        if k in ("paths", "rows", "matrix"):
            continue
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            out += _numbers(v, f"{name}.")
        elif isinstance(v, (float, np.floating)):
            out.append(f"- {name}: {v:.4g}")
        elif isinstance(v, (int, str, tuple, list)):
            out.append(f"- {name}: {v}")
    return out


def build_report(res: dict[str, Any], cmp: dict[str, Any]) -> str:
    """Ghép nội dung report_numbers.md."""
    lines = ["# Số liệu cho báo cáo (sinh tự động bởi run_all.py)", "", "## Cấu hình máy và phần mềm", ""]
    lines += [f"- {k}: {v}" for k, v in system_info().items()]
    lines += [f"- Đo thời gian: trung bình {BENCH_REPEAT} lần, bỏ {BENCH_WARMUP} lần warm-up (time.perf_counter).", ""]
    h6 = res["Hinh6"]
    lines += ["## Hình 6", "", f"- Thời gian tìm góc {h6['t_detect_ms']:.2f} ms, nắn chỉnh {h6['t_rectify_ms']:.2f} ms.", ""]
    for name in ("Hinh2", "Hinh3", "Hinh4", "Hinh5", "Hinh6"):
        lines += [f"## {name}", "", *_numbers(res[name]), ""]
    lines += ["## Sai số ma trận (200 trường hợp ngẫu nhiên)", ""]
    lines += [f"- {k}: tuyệt đối {e.abs_max:.2e}, tương đối {e.rel_max:.2e}, chiếu lại tự tính {e.reproj_ref:.2e} px, "
              f"OpenCV {e.reproj_cv:.2e} px" for k, e in cmp["Bang3"]["matrix_errs"].items()]
    return "\n".join(lines) + "\n"


def write_report(res: dict[str, Any], cmp: dict[str, Any], path: Path = REPORT_NUMBERS_PATH) -> Path:
    """Ghi report_numbers.md và trả về đường dẫn."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(res, cmp), encoding="utf-8")
    return path
