"""
工单编号：CV-安防智能体V1-需求分析与拆解任务工单

生成 architecture_diagram.png。
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "architecture_diagram.png"


def load_font(size: int, bold: bool = False):
    candidates = []
    if bold:
        candidates.extend(
            [
                "C:/Windows/Fonts/msyhbd.ttc",
                "C:/Windows/Fonts/simhei.ttf",
                "C:/Windows/Fonts/arialbd.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                "C:/Windows/Fonts/msyh.ttc",
                "C:/Windows/Fonts/simsun.ttc",
                "C:/Windows/Fonts/arial.ttf",
            ]
        )
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def draw_centered(draw: ImageDraw.ImageDraw, box, text, font, fill):
    left, top, right, bottom = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=4)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = left + (right - left - text_w) / 2
    y = top + (bottom - top - text_h) / 2
    draw.multiline_text((x, y), text, font=font, fill=fill, spacing=4, align="center")


def draw_box(draw: ImageDraw.ImageDraw, x, y, w, h, color, text, font):
    draw.rounded_rectangle((x, y, x + w, y + h), radius=22, fill=color, outline=(255, 255, 255), width=2)
    draw_centered(draw, (x, y, x + w, y + h), text, font, (255, 255, 255))


def draw_arrow(draw: ImageDraw.ImageDraw, x1, y1, x2, y2, label, font, color=(67, 86, 99)):
    draw.line((x1, y1, x2, y2), fill=color, width=4)
    if x1 != x2:
        direction = 1 if x2 > x1 else -1
        head_x = x2
        head_y = y2
        draw.polygon(
            [
                (head_x, head_y),
                (head_x - 16 * direction, head_y - 8),
                (head_x - 16 * direction, head_y + 8),
            ],
            fill=color,
        )
    else:
        direction = 1 if y2 > y1 else -1
        head_x = x2
        head_y = y2
        draw.polygon(
            [
                (head_x, head_y),
                (head_x - 8, head_y - 16 * direction),
                (head_x + 8, head_y - 16 * direction),
            ],
            fill=color,
        )
    mx = (x1 + x2) / 2
    my = (y1 + y2) / 2
    bbox = draw.textbbox((0, 0), label, font=font)
    padding = 10
    draw.rounded_rectangle(
        (mx - (bbox[2] - bbox[0]) / 2 - padding, my - 18, mx + (bbox[2] - bbox[0]) / 2 + padding, my + 10),
        radius=10,
        fill=(255, 255, 255),
    )
    draw.text((mx - (bbox[2] - bbox[0]) / 2, my - 16), label, font=font, fill=(55, 65, 81))


def main():
    width, height = 1600, 960
    image = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(image)

    title_font = load_font(34, bold=True)
    subtitle_font = load_font(18)
    box_font = load_font(22, bold=True)
    label_font = load_font(18)
    note_font = load_font(17)

    draw.rounded_rectangle((28, 28, width - 28, height - 28), radius=28, outline=(203, 213, 225), width=2)
    draw.text((60, 52), "安防智能体多智能体架构图", font=title_font, fill=(15, 23, 42))
    draw.text((60, 100), "工单编号：CV-安防智能体V1-需求分析与拆解任务工单", font=subtitle_font, fill=(71, 85, 105))

    boxes = {
        "camera": (80, 250, 220, 88, (59, 130, 246), "摄像头 / 视频源"),
        "video": (360, 250, 220, 88, (13, 148, 136), "视频采集Agent"),
        "detect": (640, 250, 220, 88, (245, 158, 11), "检测Agent"),
        "alert": (920, 250, 220, 88, (220, 38, 38), "告警Agent"),
        "report": (1200, 250, 220, 88, (147, 51, 234), "报告Agent"),
        "ops": (1060, 540, 280, 88, (71, 85, 105), "安全管理员 / 值班人员"),
        "store": (520, 540, 300, 88, (15, 118, 110), "事件存储 / 日志 / 截图"),
    }

    for x, y, w, h, color, text in boxes.values():
        draw_box(draw, x, y, w, h, color, text, box_font)

    draw_arrow(draw, 300, 294, 360, 294, "视频流", label_font)
    draw_arrow(draw, 580, 294, 640, 294, "帧消息", label_font)
    draw_arrow(draw, 860, 294, 920, 294, "检测结果", label_font)
    draw_arrow(draw, 1140, 294, 1200, 294, "归档请求", label_font)
    draw_arrow(draw, 1030, 338, 1180, 540, "实时告警", label_font)
    draw_arrow(draw, 750, 338, 670, 540, "截图/日志", label_font)
    draw_arrow(draw, 1310, 338, 1310, 540, "事件摘要", label_font)

    notes = [
        ("视频采集Agent", "负责拉流、抽帧、补充场景与 ROI 元数据", (360, 370)),
        ("检测Agent", "负责目标检测、基础事件识别与结构化输出", (640, 370)),
        ("告警Agent", "负责规则判断、去重抑制、通知分发", (920, 370)),
        ("报告Agent", "负责归档、统计和日报生成", (1200, 370)),
    ]

    for title, desc, (x, y) in notes:
        draw.rounded_rectangle((x - 10, y - 8, x + 250, y + 52), radius=14, fill=(255, 255, 255), outline=(226, 232, 240))
        draw.text((x + 8, y), title, font=label_font, fill=(30, 41, 59))
        draw.text((x + 8, y + 24), desc, font=note_font, fill=(71, 85, 105))

    footer = "MVP 范围：先跑通施工现场未戴安全帽检测 -> 告警 -> 归档闭环，再逐步扩展睡岗、火烟、徘徊等事件。"
    draw.rounded_rectangle((60, 820, width - 60, 892), radius=18, fill=(241, 245, 249))
    draw.text((82, 845), footer, font=subtitle_font, fill=(51, 65, 85))

    image.save(OUT)


if __name__ == "__main__":
    main()
