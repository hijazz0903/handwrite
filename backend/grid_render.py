"""2026-12-26：稿纸逐格手写渲染器。

根据 grid_detect 识别出的精确格子坐标（每行 y0/y1 与每列 x0/x1），把每个字符精准落入对应格子内，
再交由 handright 的笔画扰动渲染器（_Renderer）进行笔画偏移、旋转与墨色深浅渲染。
这样既保证 20×20 等高密度方格整页零累积漂移，又完整保留真实手写笔迹质感。
"""

import copy
import math
import random
import re
from typing import Any, Iterator, Optional

from handright import Template
from handright._core import (
    _BLACK,
    _INTERNAL_MODE,
    _WHITE,
    _Renderer,
    _draw_strikethrough,
)
from handright._util import Page, gauss
from PIL import Image, ImageDraw

# 与 app.py 保持一致的分页与右对齐标记
_PAGE_BREAK_RE = re.compile(r"(?m)^[ \t]*-{3,}[ \t]*$")
_RIGHT_ALIGN_RE = re.compile(r"^[ \t]*>>>[ \t]?")

# 靠左下排布的中文/英文点号标点
_BOTTOM_LEFT_PUNCT = set("，。、；：,.")
# 靠左上排布的后引号
_TOP_LEFT_PUNCT = set("”’")
# 靠右上排布的前引号
_TOP_RIGHT_PUNCT = set("“‘")
# 行首禁则（避头标点）：自动换行时若落在下一行第 1 格，附排在上一行末格右下角
_NO_LINE_START_PUNCT = set("，。！？、；：》”’】）,.!?;:)]")

# 用于校准字体纵向中线的标准满高汉字
_REF_CHARS = ("国", "永", "中", "大", "木", "日")


class _GlyphMetricsCache:
    """缓存字符在特定字号下的真实墨迹外接框 (ink_l, ink_t, ink_r, ink_b)。

    Pillow 的 font.getbbox() 在部分手写字体里包含左右留白（advance），
    实画到极小临时 1-bit 位图上取 getbbox() 才能拿到真正的笔画范围，确保每个字在格内居中准确。
    """

    def __init__(self, base_font) -> None:
        self._base_font = base_font
        self._fonts: dict[int, Any] = {base_font.size: base_font}
        self._bboxes: dict[tuple[int, str], Optional[tuple[int, int, int, int]]] = {}
        self.base_size: int = max(1, int(base_font.size))
        self.ref_top, self.ref_bottom = self._compute_reference_vertical_bounds()
        self.ref_cy: float = (self.ref_top + self.ref_bottom) / 2.0

    def get_font(self, size: int):
        size = max(6, int(size))
        font = self._fonts.get(size)
        if font is None:
            font = self._base_font.font_variant(size=size)
            self._fonts[size] = font
        return font

    def get_ink_bbox(self, char: str, size: int) -> Optional[tuple[int, int, int, int]]:
        key = (size, char)
        if key in self._bboxes:
            return self._bboxes[key]

        font = self.get_font(size)
        pad = max(16, size)
        canvas_size = max(64, size * 4)
        scratch = Image.new("1", (canvas_size, canvas_size), 0)
        draw = ImageDraw.Draw(scratch)
        draw.text((pad, pad), char, fill=1, font=font)
        raw = scratch.getbbox()
        if raw is None:
            self._bboxes[key] = None
            return None
        bbox = (raw[0] - pad, raw[1] - pad, raw[2] - pad, raw[3] - pad)
        self._bboxes[key] = bbox
        return bbox

    def _compute_reference_vertical_bounds(self) -> tuple[float, float]:
        tops: list[int] = []
        bottoms: list[int] = []
        for ch in _REF_CHARS:
            bb = self.get_ink_bbox(ch, self.base_size)
            if bb is not None:
                tops.append(bb[1])
                bottoms.append(bb[3])
        if tops and bottoms:
            tops.sort()
            bottoms.sort()
            mid = len(tops) // 2
            return float(tops[mid]), float(bottoms[mid])
        ascent, descent = self._base_font.getmetrics()
        return 0.0, float(ascent + descent)


def _split_manual_pages(text: str) -> list[str]:
    """按手动分页符（独立一行 ---）切分文本，行为与 app.py 保持一致。"""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not _PAGE_BREAK_RE.search(normalized):
        return [normalized]

    raw_chunks = _PAGE_BREAK_RE.split(normalized)
    chunks: list[str] = []
    for idx, chunk in enumerate(raw_chunks):
        if idx > 0 and chunk.startswith("\n"):
            chunk = chunk[1:]
        if idx < len(raw_chunks) - 1 and chunk.endswith("\n"):
            chunk = chunk[:-1]
        if chunk.strip():
            chunks.append(chunk)
    return chunks or [""]


def _pick_wrong_char(text: str, rand: random.Random) -> Optional[str]:
    """为涂改功能随机挑选一个非空白、非行末标点的字。"""
    candidates = [
        ch for ch in text if not ch.isspace() and ch not in _NO_LINE_START_PUNCT
    ]
    if not candidates:
        return None
    return candidates[rand.randint(0, len(candidates) - 1)]


def _layout_chunk_to_pages(
    chunk: str,
    row_list: list[dict[str, Any]],
    strikethrough_prob: float,
    rand: random.Random,
) -> list[list[dict[str, Any]]]:
    """把一段文本逐字分配到一页或多页的格子中。

    返回每页的绘制指令列表，每条指令包含:
    - cell: (x0, y0, x1, y1)
    - char: str
    - strikethrough: bool
    - tucked: bool（行末避头标点，附排在该格右下角）
    """
    num_rows = len(row_list)
    if num_rows == 0:
        return []

    pages: list[list[dict[str, Any]]] = []
    current_ops: list[dict[str, Any]] = []
    row_idx = 0
    col_idx = 0
    last_cell_op: Optional[dict[str, Any]] = None
    last_cell_has_tucked = False

    def flush_page() -> None:
        nonlocal current_ops, row_idx, col_idx, last_cell_op, last_cell_has_tucked
        pages.append(current_ops)
        current_ops = []
        row_idx = 0
        col_idx = 0
        last_cell_op = None
        last_cell_has_tucked = False

    def advance_row() -> None:
        nonlocal row_idx, col_idx
        row_idx += 1
        col_idx = 0
        if row_idx >= num_rows:
            flush_page()

    def current_cell() -> tuple[int, int, int, int]:
        row = row_list[row_idx]
        x0, x1 = row["cols"][col_idx]
        return (int(x0), int(row["y0"]), int(x1), int(row["y1"]))

    def advance_cell() -> bool:
        """前进一格，返回是否触发了自动换行。"""
        nonlocal col_idx
        col_idx += 1
        if col_idx >= len(row_list[row_idx]["cols"]):
            advance_row()
            return True
        return False

    lines = chunk.split("\n")
    for line_i, raw_line in enumerate(lines):
        if line_i > 0:
            # 显式换行：如果刚刚才自动换完行且还在行首，不再额外空行；否则换到下一行
            if col_idx > 0 or raw_line == "" or (line_i > 0 and lines[line_i - 1] == ""):
                advance_row()
            last_cell_op = None
            last_cell_has_tucked = False

        marker = _RIGHT_ALIGN_RE.match(raw_line)
        if marker:
            content = raw_line[marker.end() :]
            if not content:
                continue
            row_cols = len(row_list[row_idx]["cols"])
            # 右对齐行：若本行放得下则靠右放置，否则从行首正常排布
            if len(content) <= row_cols:
                col_idx = row_cols - len(content)
            line_chars = content
            allow_tuck = False
        else:
            line_chars = raw_line
            allow_tuck = True

        just_wrapped = False
        for ch in line_chars:
            if ch == "\t":
                # 制表符空两格（符合中文段首缩进习惯）
                for _ in range(2):
                    just_wrapped = advance_cell()
                last_cell_op = None
                last_cell_has_tucked = False
                continue

            if ch in (" ", "\u3000"):
                just_wrapped = advance_cell()
                last_cell_op = None
                last_cell_has_tucked = False
                continue

            # 行首避头标点：刚触发自动换行时，把标点附排在上一行末格右下角
            if (
                allow_tuck
                and just_wrapped
                and col_idx == 0
                and ch in _NO_LINE_START_PUNCT
                and last_cell_op is not None
                and not last_cell_has_tucked
            ):
                # 若刚刚换了新页，把避头标点附加到上一页的最后一格
                target_ops = (
                    pages[-1]
                    if (row_idx == 0 and len(current_ops) == 0 and len(pages) > 0)
                    else current_ops
                )
                target_ops.append(
                    {
                        "cell": last_cell_op["cell"],
                        "char": ch,
                        "strikethrough": False,
                        "tucked": True,
                    }
                )
                last_cell_has_tucked = True
                just_wrapped = False
                continue

            # 随机涂改：在当前格先写错字并划掉，再把正确的字写到下一格
            if strikethrough_prob > 0 and rand.random() < strikethrough_prob:
                wrong_ch = _pick_wrong_char(chunk, rand)
                if wrong_ch is not None:
                    wrong_op = {
                        "cell": current_cell(),
                        "char": wrong_ch,
                        "strikethrough": True,
                        "tucked": False,
                    }
                    current_ops.append(wrong_op)
                    last_cell_op = wrong_op
                    last_cell_has_tucked = False
                    just_wrapped = advance_cell()

            op = {
                "cell": current_cell(),
                "char": ch,
                "strikethrough": False,
                "tucked": False,
            }
            current_ops.append(op)
            last_cell_op = op
            last_cell_has_tucked = False
            just_wrapped = advance_cell()

    if current_ops or not pages:
        pages.append(current_ops)
    return pages


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _draw_grid_page(
    page: Page,
    ops: list[dict[str, Any]],
    tpl: Template,
    metrics: _GlyphMetricsCache,
    rand: random.Random,
) -> None:
    """把一页的所有格子绘制指令画到 1-bit Page 位图上。"""
    draw = page.draw()
    page_w = page.width()
    page_h = page.height()
    base_size = metrics.base_size
    font_size_sigma = float(tpl.get_font_size_sigma() or 0)
    word_sigma = float(tpl.get_word_spacing_sigma() or 0)
    line_sigma = float(tpl.get_line_spacing_sigma() or 0)

    for op in ops:
        x0, y0, x1, y1 = op["cell"]
        cell_w = float(x1 - x0 + 1)
        cell_h = float(y1 - y0 + 1)
        cell_cx = (x0 + x1) / 2.0
        cell_cy = (y0 + y1) / 2.0
        char = op["char"]

        if op["tucked"]:
            # 行末避头标点：略小一号，附排在末格右下边缘
            tuck_size = max(8, int(round(base_size * 0.82)))
            ink = metrics.get_ink_bbox(char, tuck_size)
            if ink is None:
                continue
            ink_l, ink_t, ink_r, ink_b = ink
            ink_w = ink_r - ink_l
            ink_h = ink_b - ink_t
            target_x = min(float(page_w - ink_w - 2), x1 + max(1.0, cell_w * 0.04))
            target_y = min(float(page_h - ink_h - 2), y1 - ink_h - 1.0)
            draw_x = round(target_x - ink_l)
            draw_y = round(target_y - ink_t)
            draw.text((draw_x, draw_y), char, fill=_WHITE, font=metrics.get_font(tuck_size))
            continue

        # 采样当前字符字号（保持合理下限，避免过度超出格框）
        max_size = max(base_size, int(round(min(cell_w, cell_h) * 1.1)))
        actual_size = max(
            8, min(max_size, int(round(gauss(rand, base_size, font_size_sigma))))
        )
        ink = metrics.get_ink_bbox(char, actual_size)
        if ink is None:
            continue
        ink_l, ink_t, ink_r, ink_b = ink
        ink_w = float(ink_r - ink_l)
        ink_h = float(ink_b - ink_t)
        ink_cx = (ink_l + ink_r) / 2.0
        ink_cy = (ink_t + ink_b) / 2.0

        # 水平定位：标点按中文稿纸习惯靠左/靠右，正文字符按真实墨迹严格居中
        if char in _BOTTOM_LEFT_PUNCT:
            target_cx = x0 + cell_w * 0.30
        elif char in _TOP_LEFT_PUNCT:
            target_cx = x0 + cell_w * 0.32
        elif char in _TOP_RIGHT_PUNCT:
            target_cx = x0 + cell_w * 0.70
        else:
            target_cx = cell_cx
        draw_x = target_cx - ink_cx

        # 纵向定位：按标准汉字参考中线对齐，保留标点（，。、“”）与英文字母的自然基线位置
        scale = actual_size / float(base_size)
        ref_cy_scaled = metrics.ref_cy * scale
        draw_y = cell_cy - ref_cy_scaled

        # 若字形本身放得下但参考基线使其轻微触边，温和夹回格内
        pad_x = max(1.0, cell_w * 0.03)
        pad_y = max(1.0, cell_h * 0.03)
        if ink_w <= cell_w - 2 * pad_x:
            draw_x = _clamp(draw_x, x0 + pad_x - ink_l, x1 - pad_x - ink_r)
        else:
            draw_x = cell_cx - ink_cx

        if ink_h <= cell_h - 2 * pad_y:
            draw_y = _clamp(draw_y, y0 + pad_y - ink_t, y1 - pad_y - ink_b)
        else:
            draw_y = cell_cy - ink_cy

        # 格内自然手写位置微扰（严格限幅，绝不跨格，也绝不累积漂移）
        max_jx = max(0.0, min(cell_w * 0.06, (cell_w - ink_w) * 0.35))
        max_jy = max(0.0, min(cell_h * 0.06, (cell_h - ink_h) * 0.35))
        jx = (
            _clamp(gauss(rand, 0.0, min(word_sigma, max_jx)), -max_jx, max_jx)
            if word_sigma > 0 and max_jx > 0
            else 0.0
        )
        jy = (
            _clamp(gauss(rand, 0.0, min(line_sigma, max_jy)), -max_jy, max_jy)
            if line_sigma > 0 and max_jy > 0
            else 0.0
        )

        final_x = round(draw_x + jx)
        final_y = round(draw_y + jy)
        draw.text(
            (final_x, final_y),
            char,
            fill=_WHITE,
            font=metrics.get_font(actual_size),
        )

        if op["strikethrough"]:
            # 涂改斜线画在当前格子区域内
            strike_x = x0 + (cell_w - base_size) / 2.0
            strike_y = y0 + (cell_h - base_size) / 2.0
            _draw_strikethrough(draw, strike_x, strike_y, tpl, rand)


def _draft_grid_pages(
    text: str,
    template: Template,
    grid_layout: dict[str, Any],
    seeds: Optional[list[Any]] = None,
) -> Iterator[Page]:
    """把整篇文本排布为一系列 1-bit Page，每页已按格子精准绘制。"""
    row_list = grid_layout["rowList"]
    chunks = _split_manual_pages(text)
    metrics = _GlyphMetricsCache(template.get_font())
    strikethrough_prob = float(template.get_strikethrough_probability() or 0.0)
    page_num = 0

    for idx, chunk in enumerate(chunks):
        chunk_seed = seeds[idx] if (seeds is not None and idx < len(seeds)) else None
        rand = random.Random(x=chunk_seed)
        page_ops_list = _layout_chunk_to_pages(chunk, row_list, strikethrough_prob, rand)
        for ops in page_ops_list:
            page = Page(_INTERNAL_MODE, template.get_size(), _BLACK, page_num)
            _draw_grid_page(page, ops, template, metrics, rand)
            page_num += 1
            yield page


def _adapt_template_for_grid(template: Template) -> Template:
    """按当前字号比例限制笔画扰动与涂改线宽。

    前端高级参数默认值（perturb=3, strikethrough_width=8）是按 124px 大字号调的；
    稿纸格子通常只有 40-65px，不按字号上限约束会把笔画吹散、涂改线画成粗黑条。
    同时保留用户设为 0（关闭扰动）的语义。
    """
    adapted = copy.copy(template)
    font_size = max(8, int(template.get_font().size))
    max_perturb = max(1.0, font_size / 32.0)
    if (adapted.get_perturb_x_sigma() or 0) > max_perturb:
        adapted.set_perturb_x_sigma(max_perturb)
    if (adapted.get_perturb_y_sigma() or 0) > max_perturb:
        adapted.set_perturb_y_sigma(max_perturb)

    max_strike_w = max(2.0, font_size / 14.0)
    if (adapted.get_strikethrough_width() or 0) > max_strike_w:
        adapted.set_strikethrough_width(max_strike_w)
    max_strike_w_sigma = max(1.0, font_size / 32.0)
    if (adapted.get_strikethrough_width_sigma() or 0) > max_strike_w_sigma:
        adapted.set_strikethrough_width_sigma(max_strike_w_sigma)
    return adapted


def handwrite_grid(
    text: str,
    template: Template,
    grid_layout: dict[str, Any],
    seeds: Optional[list[Any]] = None,
) -> Iterator[Image.Image]:
    """按稿纸方格逐格渲染手写图像，返回惰性 PIL.Image 迭代器（与 handwrite 接口一致）。"""
    render_tpl = _adapt_template_for_grid(template)
    renderer_seed = seeds[0] if seeds else None
    renderer = _Renderer((render_tpl,), seed=renderer_seed)
    pages = _draft_grid_pages(text, render_tpl, grid_layout, seeds=seeds)
    return map(renderer, pages)
