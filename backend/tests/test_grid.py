import asyncio
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import UploadFile
from handright import Template
from PIL import Image, ImageDraw, ImageFont
from starlette.requests import Request

import app as app_module
from app import GenerateHandwritingParams, generate_handwriting_impl
from grid_detect import detect_grid, detect_grid_from_pil, validate_grid_layout
from grid_render import _adapt_template_for_grid, handwrite_grid

FONT_PATH = Path(__file__).resolve().parents[1] / "font_assets" / "云烟体.ttf"


def make_manuscript_paper(
    rows=10,
    cols=12,
    cell_w=60,
    cell_h=60,
    row_gap=28,
    margin_x=80,
    margin_y=80,
    line_color=(220, 60, 60),
    bg_color=(255, 255, 255),
    line_width=2,
    dashed_tianzige=False,
    add_gap_labels=False,
    shading=False,
):
    """合成标准方格稿纸（支持分体行、连格纸、田字格虚线、行间字数标记与光照渐变）。"""
    grid_w = cols * cell_w
    grid_h = rows * cell_h + max(0, rows - 1) * row_gap
    width = grid_w + margin_x * 2
    height = grid_h + margin_y * 2

    img = Image.new("RGB", (width, height), bg_color)
    if shading:
        # 模拟手机拍照时的非均匀光照阴影
        arr = np.asarray(img, dtype=np.float32)
        grad = np.linspace(0.0, 35.0, width, dtype=np.float32)[None, :, None]
        arr = np.clip(arr - grad, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    draw = ImageDraw.Draw(img)
    for r in range(rows):
        y0 = margin_y + r * (cell_h + row_gap)
        y1 = y0 + cell_h
        # 上下横线
        draw.line([(margin_x, y0), (margin_x + grid_w, y0)], fill=line_color, width=line_width)
        draw.line([(margin_x, y1), (margin_x + grid_w, y1)], fill=line_color, width=line_width)
        # 竖线
        for c in range(cols + 1):
            x = margin_x + c * cell_w
            draw.line([(x, y0), (x, y1)], fill=line_color, width=line_width)

        if dashed_tianzige:
            # 格内虚线十字
            ym = (y0 + y1) // 2
            for x in range(margin_x + 4, margin_x + grid_w - 4, 12):
                draw.line([(x, ym), (min(x + 4, margin_x + grid_w), ym)], fill=line_color, width=1)
            for c in range(cols):
                xm = margin_x + c * cell_w + cell_w // 2
                for y in range(y0 + 4, y1 - 4, 12):
                    draw.line([(xm, y), (xm, min(y + 4, y1))], fill=line_color, width=1)

        if add_gap_labels and row_gap >= 20 and r < rows - 1:
            # 模拟行间印着的“200字”之类小字标记
            draw.rectangle(
                [margin_x + grid_w - 40, y1 + 6, margin_x + grid_w - 10, y1 + 16],
                fill=line_color,
            )

    return img


def make_ruled_notebook_paper(width=800, height=1000, line_spacing=70):
    """合成只有横线、没有竖线的普通横线笔记本背景。"""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 80
    while y < height - 80:
        draw.rectangle([60, y, width - 60, y + 6], fill=(20, 20, 25))
        y += line_spacing
    return img


def pil_to_png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class GridDetectTest(unittest.TestCase):
    def test_detects_separated_row_red_manuscript_paper(self):
        img = make_manuscript_paper(rows=10, cols=12, cell_w=60, cell_h=60, row_gap=28)
        grid = detect_grid_from_pil(img)

        self.assertIsNotNone(grid)
        self.assertEqual(grid["rows"], 10)
        self.assertEqual(grid["cols"], 12)
        self.assertEqual(grid["totalCells"], 120)
        self.assertAlmostEqual(grid["cellWidth"], 58, delta=3)
        self.assertAlmostEqual(grid["cellHeight"], 58, delta=3)
        self.assertAlmostEqual(grid["lineSpacing"], 88, delta=3)
        self.assertGreaterEqual(grid["recommendedFontSize"], 36)
        self.assertLessEqual(grid["recommendedFontSize"], 54)

    def test_detects_continuous_full_grid_without_row_gaps(self):
        img = make_manuscript_paper(
            rows=8, cols=10, cell_w=64, cell_h=64, row_gap=0, line_color=(40, 140, 80)
        )
        grid = detect_grid_from_pil(img)

        self.assertIsNotNone(grid)
        self.assertEqual(grid["rows"], 8)
        self.assertEqual(grid["cols"], 10)
        self.assertEqual(grid["totalCells"], 80)

    def test_detects_tianzige_outer_cells_ignoring_dashed_inner_cross(self):
        img = make_manuscript_paper(
            rows=6, cols=8, cell_w=72, cell_h=72, row_gap=20, dashed_tianzige=True
        )
        grid = detect_grid_from_pil(img)

        self.assertIsNotNone(grid)
        self.assertEqual(grid["rows"], 6)
        self.assertEqual(grid["cols"], 8)

    def test_detects_pale_lines_with_shading_and_gap_labels(self):
        img = make_manuscript_paper(
            rows=8,
            cols=10,
            cell_w=60,
            cell_h=60,
            row_gap=26,
            line_color=(185, 195, 185),
            add_gap_labels=True,
            shading=True,
        )
        grid = detect_grid_from_pil(img)

        self.assertIsNotNone(grid)
        self.assertEqual(grid["rows"], 8)
        self.assertEqual(grid["cols"], 10)

    def test_rejects_horizontal_ruled_notebook_paper(self):
        img = make_ruled_notebook_paper()
        self.assertIsNone(detect_grid_from_pil(img))

    def test_rejects_blank_and_gradient_and_corrupt_files(self):
        self.assertIsNone(detect_grid_from_pil(Image.new("RGB", (800, 1000), "white")))
        gradient = Image.linear_gradient("L").resize((800, 1000)).convert("RGB")
        self.assertIsNone(detect_grid_from_pil(gradient))

        with tempfile.TemporaryDirectory() as tmpdir:
            broken = os.path.join(tmpdir, "broken.png")
            with open(broken, "wb") as fp:
                fp.write(b"not an image")
            self.assertIsNone(detect_grid(broken))

    def test_validate_grid_layout_checks_dimensions_and_bounds(self):
        img = make_manuscript_paper(rows=4, cols=5)
        grid = detect_grid_from_pil(img)

        self.assertIsNotNone(validate_grid_layout(grid, img.width, img.height))
        self.assertIsNone(validate_grid_layout(grid, img.width + 1, img.height))
        self.assertIsNone(validate_grid_layout({"imageWidth": img.width, "imageHeight": img.height}, img.width, img.height))


class GridRenderTest(unittest.TestCase):
    def setUp(self):
        self.font = ImageFont.truetype(str(FONT_PATH), size=44)

    def _make_template(self, bg, font_size=44, **kwargs):
        font = ImageFont.truetype(str(FONT_PATH), size=font_size)
        defaults = dict(
            background=bg,
            font=font,
            line_spacing=88,
            left_margin=80,
            top_margin=80,
            right_margin=80,
            bottom_margin=80,
            word_spacing=0,
            line_spacing_sigma=0,
            font_size_sigma=0,
            word_spacing_sigma=0,
            perturb_x_sigma=0,
            perturb_y_sigma=0,
            perturb_theta_sigma=0,
            strikethrough_probability=0,
            strikethrough_width=4,
            ink_depth_sigma=0,
        )
        defaults.update(kwargs)
        return Template(**defaults)

    def _cell_has_ink(self, rendered: Image.Image, bg: Image.Image, cell):
        x0, y0, x1, y1 = cell
        diff = np.abs(
            np.asarray(rendered.crop((x0, y0, x1 + 1, y1 + 1)), dtype=np.int16)
            - np.asarray(bg.crop((x0, y0, x1 + 1, y1 + 1)), dtype=np.int16)
        )
        return int((diff.max(axis=2) > 40).sum())

    def test_each_character_lands_in_its_exact_cell_and_spaces_stay_empty(self):
        bg = make_manuscript_paper(rows=4, cols=6, cell_w=60, cell_h=60, row_gap=24)
        grid = detect_grid_from_pil(bg)
        tpl = self._make_template(bg, font_size=grid["recommendedFontSize"])

        # 首行空两格 + 4 个汉字（占满第 1 行），第 2 行写 2 个字
        text = "\u3000\u3000春风拂面\n花开"
        pages = list(handwrite_grid(text, tpl, grid, seeds=["s1"]))
        self.assertEqual(len(pages), 1)
        page = pages[0]

        row0 = grid["rowList"][0]
        row1 = grid["rowList"][1]
        # 第 1 行前两格为空格，应该完全没有墨迹
        self.assertEqual(self._cell_has_ink(page, bg, (row0["cols"][0][0], row0["y0"], row0["cols"][0][1], row0["y1"])), 0)
        self.assertEqual(self._cell_has_ink(page, bg, (row0["cols"][1][0], row0["y0"], row0["cols"][1][1], row0["y1"])), 0)
        # 第 1 行第 3~6 格都有墨迹
        for col_idx in range(2, 6):
            cell = (row0["cols"][col_idx][0], row0["y0"], row0["cols"][col_idx][1], row0["y1"])
            self.assertGreater(self._cell_has_ink(page, bg, cell), 20)
        # 第 2 行前 2 格有墨迹，后 4 格为空
        for col_idx in range(0, 2):
            cell = (row1["cols"][col_idx][0], row1["y0"], row1["cols"][col_idx][1], row1["y1"])
            self.assertGreater(self._cell_has_ink(page, bg, cell), 20)
        for col_idx in range(2, 6):
            cell = (row1["cols"][col_idx][0], row1["y0"], row1["cols"][col_idx][1], row1["y1"])
            self.assertEqual(self._cell_has_ink(page, bg, cell), 0)

    def test_pagination_manual_page_break_and_right_align(self):
        bg = make_manuscript_paper(rows=2, cols=4, cell_w=60, cell_h=60, row_gap=20)
        grid = detect_grid_from_pil(bg)
        tpl = self._make_template(bg, font_size=grid["recommendedFontSize"])

        # 2x4=8 格，10 个字应自动溢出到 2 页
        overflow_pages = list(handwrite_grid("一二三四五六七八九十", tpl, grid, seeds=["s2"]))
        self.assertEqual(len(overflow_pages), 2)

        # 手动分页符 --- 拆成 2 页，第二页落款 >>> 张三 靠右放在最后两格
        letter_pages = list(handwrite_grid("你好\n---\n>>> 张三", tpl, grid, seeds=["a", "b"]))
        self.assertEqual(len(letter_pages), 2)
        p2 = letter_pages[1]
        r0 = grid["rowList"][0]
        self.assertEqual(self._cell_has_ink(p2, bg, (r0["cols"][0][0], r0["y0"], r0["cols"][0][1], r0["y1"])), 0)
        self.assertEqual(self._cell_has_ink(p2, bg, (r0["cols"][1][0], r0["y0"], r0["cols"][1][1], r0["y1"])), 0)
        self.assertGreater(self._cell_has_ink(p2, bg, (r0["cols"][2][0], r0["y0"], r0["cols"][2][1], r0["y1"])), 20)
        self.assertGreater(self._cell_has_ink(p2, bg, (r0["cols"][3][0], r0["y0"], r0["cols"][3][1], r0["y1"])), 20)

    def test_tucks_closing_punctuation_instead_of_starting_new_line(self):
        bg = make_manuscript_paper(rows=3, cols=4, cell_w=60, cell_h=60, row_gap=20)
        grid = detect_grid_from_pil(bg)
        tpl = self._make_template(bg, font_size=grid["recommendedFontSize"])

        # 前 4 个字正好填满第 1 行，句号应当避头附排在末格边缘，而非占第 2 行第 1 格
        pages = list(handwrite_grid("春眠不觉。", tpl, grid, seeds=["s3"]))
        self.assertEqual(len(pages), 1)
        r1 = grid["rowList"][1]
        first_cell_row1 = (r1["cols"][0][0], r1["y0"], r1["cols"][0][1], r1["y1"])
        self.assertEqual(self._cell_has_ink(pages[0], bg, first_cell_row1), 0)

    def test_transparent_rgba_background_keeps_alpha_channel(self):
        bg = make_manuscript_paper(rows=3, cols=4, cell_w=60, cell_h=60, row_gap=20)
        grid = detect_grid_from_pil(bg)
        rgba_canvas = Image.new("RGBA", bg.size, (0, 0, 0, 0))
        tpl = self._make_template(rgba_canvas, font_size=grid["recommendedFontSize"], fill=(0, 0, 0, 255))

        pages = list(handwrite_grid("透明测试", tpl, grid, seeds=["s4"]))
        self.assertEqual(pages[0].mode, "RGBA")
        alpha = np.asarray(pages[0])[..., 3]
        self.assertEqual(int(alpha[0, 0]), 0)
        self.assertGreater(int((alpha == 255).sum()), 100)

    def test_adapt_template_caps_large_defaults_and_preserves_zero(self):
        bg = Image.new("RGB", (400, 400), "white")
        large_default = self._make_template(
            bg, font_size=45, perturb_x_sigma=3, perturb_y_sigma=3, strikethrough_width=8
        )
        adapted = _adapt_template_for_grid(large_default)
        self.assertLess(adapted.get_perturb_x_sigma(), 2.0)
        self.assertLess(adapted.get_strikethrough_width(), 4.0)

        zero_tpl = self._make_template(
            bg, font_size=45, perturb_x_sigma=0, perturb_y_sigma=0, strikethrough_width=0
        )
        adapted_zero = _adapt_template_for_grid(zero_tpl)
        self.assertEqual(adapted_zero.get_perturb_x_sigma(), 0)
        self.assertEqual(adapted_zero.get_perturb_y_sigma(), 0)


def make_dummy_request():
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/imagefileprocess",
        "headers": [],
        "query_string": b"",
        "client": ("127.0.0.1", 12345),
        "scheme": "http",
        "server": ("testserver", 80),
    }
    return Request(scope)


class GridApiIntegrationTest(unittest.TestCase):
    def test_imagefileprocess_returns_grid_info_for_manuscript_paper(self):
        img = make_manuscript_paper(rows=6, cols=8, cell_w=60, cell_h=60, row_gap=24)
        upload = UploadFile(filename="grid.png", file=io.BytesIO(pil_to_png_bytes(img)))
        resp = asyncio.run(app_module.imagefileprocess(make_dummy_request(), file=upload))
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.body.decode("utf-8"))
        self.assertTrue(data["gridDetected"])
        self.assertEqual(data["grid"]["rows"], 6)
        self.assertEqual(data["grid"]["cols"], 8)
        self.assertEqual(data["grid"]["totalCells"], 48)
        self.assertGreater(data["grid"]["recommendedFontSize"], 0)
        self.assertGreater(data["lineSpacing"], 0)

    def test_imagefileprocess_falls_back_to_ruled_detection_for_notebook(self):
        img = make_ruled_notebook_paper()
        upload = UploadFile(filename="ruled.png", file=io.BytesIO(pil_to_png_bytes(img)))
        resp = asyncio.run(app_module.imagefileprocess(make_dummy_request(), file=upload))
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.body.decode("utf-8"))
        self.assertFalse(data["gridDetected"])
        self.assertNotIn("grid", data)
        self.assertAlmostEqual(data["marginLeft"], 60, delta=4)

    def test_generate_handwriting_grid_mode_auto_detect_and_explicit_layout(self):
        img = make_manuscript_paper(rows=4, cols=5, cell_w=60, cell_h=60, row_gap=20)
        grid = detect_grid_from_pil(img)
        bg_bytes = pil_to_png_bytes(img)

        base_kwargs = dict(
            text="\u3000\u3000秋风起兮白云飞",
            font_size=str(grid["recommendedFontSize"]),
            line_spacing=str(grid["lineSpacing"]),
            fill="(0, 0, 0, 255)",
            left_margin=str(grid["marginLeft"]),
            top_margin=str(grid["marginTop"]),
            right_margin=str(grid["marginRight"]),
            bottom_margin=str(grid["marginBottom"]),
            word_spacing="0",
            line_spacing_sigma="0",
            font_size_sigma="1",
            word_spacing_sigma="1",
            perturb_x_sigma="3",
            perturb_y_sigma="3",
            perturb_theta_sigma="0.05",
            preview="true",
            full_preview="false",
            font_option="云烟体.ttf",
            grid_mode="true",
        )

        with patch("app.psutil.cpu_percent", return_value=0):
            # 1) 前端传入 grid_layout
            resp1 = asyncio.run(
                generate_handwriting_impl(
                    "http://localhost/",
                    GenerateHandwritingParams(**base_kwargs, grid_layout=json.dumps(grid)),
                    background_image=bg_bytes,
                    font_file=None,
                )
            )
            self.assertEqual(resp1.status_code, 200)
            self.assertEqual(resp1.media_type, "image/png")
            out_img = Image.open(io.BytesIO(resp1.body))
            self.assertEqual(out_img.size, img.size)

            # 2) 不传 grid_layout，由后端自动从背景图识别
            resp2 = asyncio.run(
                generate_handwriting_impl(
                    "http://localhost/",
                    GenerateHandwritingParams(**base_kwargs),
                    background_image=bg_bytes,
                    font_file=None,
                )
            )
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(resp2.media_type, "image/png")

            # 3) PDF 导出也支持稿纸模式
            pdf_kwargs = dict(base_kwargs, preview="false", pdf_save="true")
            resp3 = asyncio.run(
                generate_handwriting_impl(
                    "http://localhost/",
                    GenerateHandwritingParams(**pdf_kwargs, grid_layout=json.dumps(grid)),
                    background_image=bg_bytes,
                    font_file=None,
                )
            )
            self.assertEqual(resp3.status_code, 200)
            self.assertEqual(resp3.media_type, "application/pdf")
            self.assertTrue(resp3.body.startswith(b"%PDF"))

            # 4) 非稿纸图片强制开 grid_mode 应返回 400 可读提示
            blank_bytes = pil_to_png_bytes(Image.new("RGB", (600, 800), "white"))
            resp4 = asyncio.run(
                generate_handwriting_impl(
                    "http://localhost/",
                    GenerateHandwritingParams(**base_kwargs),
                    background_image=blank_bytes,
                    font_file=None,
                )
            )
            self.assertEqual(resp4.status_code, 400)
            self.assertIn("稿纸方格", resp4.body.decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
