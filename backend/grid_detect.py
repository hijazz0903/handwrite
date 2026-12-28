"""2026-12-26：稿纸方格自动检测模块。

从上传的背景图片中识别方格稿纸（分体行作文纸、连格方格纸、田字格等）的精确行/列格子坐标，
供逐格手写渲染器把每个字精准落入对应格子，同时对普通横线纸、空白页、渐变图等非稿纸返回 None。
"""

from collections import Counter
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image


def _group_indices(indices: np.ndarray, max_gap: int = 2) -> list[tuple[int, int]]:
    """把连续（或间隔不超过 max_gap）的像素索引合并为 (start, end) 闭区间列表。"""
    if len(indices) == 0:
        return []
    groups: list[list[int]] = [[int(indices[0]), int(indices[0])]]
    for raw_idx in indices[1:]:
        idx = int(raw_idx)
        if idx <= groups[-1][1] + max_gap:
            groups[-1][1] = idx
        else:
            groups.append([idx, idx])
    return [(g[0], g[1]) for g in groups]


def _extract_line_mask(image_bgr: np.ndarray) -> np.ndarray:
    """颜色感知 + 局部光照归一化的网格线二值掩码。

    用中值滤波估计纸面局部底色（而非高斯模糊），避免在线条两侧产生晕染光环导致线宽膨胀，
    同时对红/绿/蓝浅色稿纸线与手机拍照造成的阴影渐变都保持高灵敏度。
    """
    h, w = image_bgr.shape[:2]
    # 缩到半分辨率做中值滤波以兼顾速度与足够大的感受野（能越过 2-6px 网格线且不沾染线色）
    scale = 2 if min(h, w) >= 600 else 1
    if scale > 1:
        small = cv2.resize(
            image_bgr, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA
        )
        ksize = 15
        bg_small = cv2.medianBlur(small, ksize)
        bg_local = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg_local = cv2.medianBlur(image_bgr, 15)

    local_diff = np.max(
        np.abs(image_bgr.astype(np.int16) - bg_local.astype(np.int16)), axis=2
    ).astype(np.uint8)

    nonzero = local_diff[local_diff > 10]
    if nonzero.size < 100:
        return np.zeros((h, w), dtype=np.uint8)

    # 在整图差分上做 Otsu，再取温和下限，既不丢浅色线也不吃压缩噪点
    otsu_thresh, _ = cv2.threshold(
        local_diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    thresh = int(max(16, min(60, otsu_thresh * 0.7)))
    mask = np.where(local_diff >= thresh, 255, 0).astype(np.uint8)
    return mask


def _find_dominant_value(values: list[float], rel_tol: float = 0.25) -> float:
    """找出值列表中最具代表性的主簇中位数，避免少量大间隔（如中缝/页眉）拉偏中位数。"""
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    # 按四舍五入后的粗桶找最密集的区间
    med = float(np.median(arr))
    best_cluster = arr
    best_count = 0
    for center in arr:
        if center <= 0:
            continue
        inliers = arr[np.abs(arr - center) <= max(3.0, center * rel_tol)]
        if inliers.size > best_count:
            best_count = inliers.size
            best_cluster = inliers
    return float(np.median(best_cluster)) if best_count > 0 else med


def _detect_vertical_lines_in_band(
    v_mask: np.ndarray, y0: int, y1: int
) -> list[tuple[int, int]]:
    """在单行内部垂直区间 [y0, y1] 中提取贯穿该行的竖线位置。"""
    bh = y1 - y0 + 1
    if bh < 10:
        return []
    pad = max(1, bh // 10)
    ya = min(y1, y0 + pad)
    yb = max(ya + 1, y1 - pad + 1)
    band = v_mask[ya:yb, :]
    if band.shape[0] <= 0:
        return []

    col_cov = (band > 0).mean(axis=0)
    # 实线竖框覆盖率接近 1.0，田字格内部虚线通常 <= 0.55
    active_x = np.where(col_cov >= 0.60)[0]
    raw_lines = _group_indices(active_x, max_gap=2)
    # 过滤掉过粗的竖条色块
    max_line_w = max(6, int(v_mask.shape[1] * 0.025))
    return [(x0, x1) for x0, x1 in raw_lines if (x1 - x0 + 1) <= max_line_w]


def _extract_cells_from_vlines(
    v_lines: list[tuple[int, int]],
    min_cell_w: float = 10.0,
) -> list[tuple[int, int]]:
    """把竖线列表转换为相邻竖线之间的格子内部 [x0, x1] 区间列表。"""
    cells: list[tuple[int, int]] = []
    for j in range(len(v_lines) - 1):
        x0 = v_lines[j][1] + 1
        x1 = v_lines[j + 1][0] - 1
        if x1 - x0 + 1 >= min_cell_w:
            cells.append((x0, x1))
    return cells


def _build_consensus_vlines(
    candidate_rows: list[dict[str, Any]], image_width: int
) -> list[tuple[int, int]]:
    """跨行汇总竖线出现频次，用于修补个别行中因扫描淡化而漏检的单条竖线。"""
    counts = np.zeros(image_width, dtype=np.int32)
    for row in candidate_rows:
        for x0, x1 in row["v_lines"]:
            counts[max(0, x0) : min(image_width, x1 + 1)] += 1
    threshold = max(2, int(len(candidate_rows) * 0.5))
    active = np.where(counts >= threshold)[0]
    return _group_indices(active, max_gap=2)


def detect_grid_from_bgr(image_bgr: np.ndarray) -> Optional[dict[str, Any]]:
    """从 BGR numpy 图像中检测方格稿纸。未检测到有效方格时返回 None。"""
    if image_bgr is None or image_bgr.ndim < 2:
        return None
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.shape[2] == 4:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)

    h, w = image_bgr.shape[:2]
    if h < 80 or w < 80:
        return None

    mask = _extract_line_mask(image_bgr)
    if not np.any(mask):
        return None

    # 1. 形态学分离横线与竖线（极小闭运算弥合 JPEG 1-2px 断线，但不黏连虚线）
    h_close = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
    )
    h_klen = max(25, w // 25)
    h_mask = cv2.morphologyEx(
        h_close, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_klen, 1))
    )

    v_close = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    )
    v_klen = max(10, min(25, h // 80))
    v_mask = cv2.morphologyEx(
        v_close, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_klen))
    )

    # 2. 水平投影提取横线
    row_proj = (h_mask > 0).sum(axis=1)
    max_row_proj = int(row_proj.max())
    if max_row_proj < w * 0.25:
        return None

    h_thresh = max(w * 0.25, max_row_proj * 0.55)
    h_lines_raw = _group_indices(np.where(row_proj >= h_thresh)[0], max_gap=2)
    max_hline_h = max(6, int(h * 0.025))
    h_lines = [(y0, y1) for y0, y1 in h_lines_raw if (y1 - y0 + 1) <= max_hline_h]
    if len(h_lines) < 3:
        return None

    # 3. 逐对相邻横线检查：只有内部存在多条贯穿竖线的带才是真正的格子行
    #    这样自动跳过分体行稿纸的行间空白、页眉标题区、中缝和双边框
    candidate_rows: list[dict[str, Any]] = []
    for i in range(len(h_lines) - 1):
        inner_y0 = h_lines[i][1] + 1
        inner_y1 = h_lines[i + 1][0] - 1
        bh = inner_y1 - inner_y0 + 1
        if bh < 12 or bh > h * 0.35:
            continue
        v_lines = _detect_vertical_lines_in_band(v_mask, inner_y0, inner_y1)
        if len(v_lines) < 4:  # 至少 3 列格子
            continue
        raw_cells = _extract_cells_from_vlines(v_lines, min_cell_w=10.0)
        if len(raw_cells) < 3:
            continue
        candidate_rows.append(
            {
                "y0": inner_y0,
                "y1": inner_y1,
                "height": bh,
                "v_lines": v_lines,
                "raw_cells": raw_cells,
            }
        )

    if len(candidate_rows) < 2:
        return None

    # 4. 过滤行高一致的格子行，并求主导格宽
    dom_h = _find_dominant_value([float(r["height"]) for r in candidate_rows])
    if dom_h < 12:
        return None

    kept_rows = [
        r for r in candidate_rows if 0.65 * dom_h <= r["height"] <= 1.45 * dom_h
    ]
    if len(kept_rows) < 2:
        return None

    all_raw_widths = [
        float(x1 - x0 + 1) for r in kept_rows for x0, x1 in r["raw_cells"]
    ]
    dom_w = _find_dominant_value(all_raw_widths)
    if dom_w < 12:
        return None

    # 格子长宽比检查：方格稿纸一般接近正方形，允许适度长方形，排除窄条或整行横框
    aspect = dom_w / dom_h
    if not (0.45 <= aspect <= 2.2):
        return None

    # 5. 利用全页共识竖线修补单行偶尔漏检的淡竖线，同时过滤双边框与中缝空隙
    consensus_v = _build_consensus_vlines(kept_rows, w)
    consensus_centers = [(a + b) / 2.0 for a, b in consensus_v]

    row_list: list[dict[str, Any]] = []
    final_widths: list[float] = []
    final_heights: list[float] = []

    for r in kept_rows:
        cols: list[list[int]] = []
        for x0, x1 in r["raw_cells"]:
            cw = x1 - x0 + 1
            if 0.65 * dom_w <= cw <= 1.40 * dom_w:
                cols.append([int(x0), int(x1)])
                final_widths.append(float(cw))
            elif 1.75 * dom_w <= cw <= 2.35 * dom_w:
                # 可能是单条竖线太淡被漏检，尝试用全页共识竖线从中间切分
                mid = (x0 + x1) / 2.0
                matches = [
                    (a, b)
                    for (a, b), c in zip(consensus_v, consensus_centers)
                    if x0 + 0.55 * dom_w <= c <= x1 - 0.55 * dom_w
                    and abs(c - mid) <= 0.35 * dom_w
                ]
                if len(matches) == 1:
                    sx0, sx1 = matches[0]
                    left_w = (sx0 - 1) - x0 + 1
                    right_w = x1 - (sx1 + 1) + 1
                    if (
                        0.65 * dom_w <= left_w <= 1.40 * dom_w
                        and 0.65 * dom_w <= right_w <= 1.40 * dom_w
                    ):
                        cols.append([int(x0), int(sx0 - 1)])
                        cols.append([int(sx1 + 1), int(x1)])
                        final_widths.append(float(left_w))
                        final_widths.append(float(right_w))
        if len(cols) >= 3:
            row_list.append(
                {
                    "y0": int(r["y0"]),
                    "y1": int(r["y1"]),
                    "cols": cols,
                }
            )
            final_heights.append(float(r["y1"] - r["y0"] + 1))

    if len(row_list) < 2 or not final_widths:
        return None

    col_counts = [len(r["cols"]) for r in row_list]
    typical_cols = Counter(col_counts).most_common(1)[0][0]
    total_cells = sum(col_counts)
    if typical_cols < 3 or total_cells < 6:
        return None

    # 一致性检验：格宽和格高应当比较均匀
    med_w = float(np.median(final_widths))
    med_h = float(np.median(final_heights))
    if np.std(final_widths) / med_w > 0.18 or np.std(final_heights) / med_h > 0.18:
        return None

    # 兼容原有边距与行距字段
    margin_left = int(min(r["cols"][0][0] for r in row_list))
    margin_right = int(max(0, w - max(r["cols"][-1][1] for r in row_list)))
    margin_top = int(row_list[0]["y0"])
    margin_bottom = int(max(0, h - row_list[-1]["y1"]))
    row_pitches = [
        row_list[i + 1]["y0"] - row_list[i]["y0"] for i in range(len(row_list) - 1)
    ]
    line_spacing = int(round(float(np.median(row_pitches)))) if row_pitches else int(round(med_h))

    # 推荐字号：约为格内最小边长的 78%，既有呼吸感又饱满自然
    recommended_font_size = max(12, int(round(min(med_w, med_h) * 0.78)))

    return {
        "rows": len(row_list),
        "cols": int(typical_cols),
        "totalCells": int(total_cells),
        "cellWidth": round(med_w, 1),
        "cellHeight": round(med_h, 1),
        "recommendedFontSize": int(recommended_font_size),
        "imageWidth": int(w),
        "imageHeight": int(h),
        "marginLeft": margin_left,
        "marginRight": margin_right,
        "marginTop": margin_top,
        "marginBottom": margin_bottom,
        "lineSpacing": line_spacing,
        "rowList": row_list,
    }


def detect_grid_from_pil(image: Image.Image) -> Optional[dict[str, Any]]:
    """从 PIL Image 检测方格稿纸。"""
    rgb = image.convert("RGB")
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    return detect_grid_from_bgr(bgr)


def detect_grid(filename: str) -> Optional[dict[str, Any]]:
    """从图片文件路径检测方格稿纸。无法读取或非稿纸时返回 None。"""
    # 使用 fromfile + imdecode 以兼容 Windows 下的中文路径
    try:
        data = np.fromfile(filename, dtype=np.uint8)
        if data.size == 0:
            return None
        image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None
    if image_bgr is None:
        return None
    return detect_grid_from_bgr(image_bgr)


def validate_grid_layout(
    grid: Any, expected_width: int, expected_height: int
) -> Optional[dict[str, Any]]:
    """校验前端传回的 grid_layout 结构与当前背景图尺寸是否匹配。"""
    if not isinstance(grid, dict):
        return None
    img_w = grid.get("imageWidth")
    img_h = grid.get("imageHeight")
    if img_w != expected_width or img_h != expected_height:
        return None

    raw_rows = grid.get("rowList")
    if not isinstance(raw_rows, list) or len(raw_rows) == 0:
        return None

    clean_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            return None
        try:
            y0 = int(row["y0"])
            y1 = int(row["y1"])
        except (KeyError, TypeError, ValueError):
            return None
        if not (0 <= y0 < y1 <= expected_height):
            return None
        raw_cols = row.get("cols")
        if not isinstance(raw_cols, list) or len(raw_cols) == 0:
            return None
        clean_cols: list[list[int]] = []
        for col in raw_cols:
            if not isinstance(col, (list, tuple)) or len(col) != 2:
                return None
            try:
                x0 = int(col[0])
                x1 = int(col[1])
            except (TypeError, ValueError):
                return None
            if not (0 <= x0 < x1 <= expected_width):
                return None
            clean_cols.append([x0, x1])
        clean_rows.append({"y0": y0, "y1": y1, "cols": clean_cols})

    if not clean_rows:
        return None

    return {
        "rows": len(clean_rows),
        "cols": int(grid.get("cols") or len(clean_rows[0]["cols"])),
        "totalCells": sum(len(r["cols"]) for r in clean_rows),
        "imageWidth": expected_width,
        "imageHeight": expected_height,
        "rowList": clean_rows,
    }
