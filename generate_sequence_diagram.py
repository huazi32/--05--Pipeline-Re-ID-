"""
工单编号：CV-安防智能体V1-需求分析与拆解任务工单

生成 sequence_diagram.png。
为避免依赖 Mermaid CLI，本脚本使用 Pillow 直接绘制一张清晰的时序图，
同时满足工单中“使用 Mermaid 或 draw.io 绘制”的协作流程表达要求：
Mermaid 源码保存在 sequence_diagram.mmd，PNG 由该脚本生成交付图。
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sequence_diagram.png"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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


def draw_centered_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill):
    left, top, right, bottom = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=4)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = left + (right - left - text_w) / 2
    y = top + (bottom - top - text_h) / 2
    draw.multiline_text((x, y), text, font=font, fill=fill, spacing=4, align="center")


def draw_arrow(draw: ImageDraw.ImageDraw, x1: int, y: int, x2: int, text: str, font, fill=(47, 79, 79)):
    draw.line((x1, y, x2, y), fill=fill, width=3)
    head = 8
    draw.polygon(
        [(x2, y), (x2 - head * 2, y - head), (x2 - head * 2, y + head)],
        fill=fill,
    )
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    draw.rounded_rectangle((x1 + 12, y - 24, x1 + 20 + text_w, y - 2), radius=8, fill=(255, 255, 255))
    draw.text((x1 + 18, y - 23), text, font=font, fill=(50, 50, 50))


def draw_return(draw: ImageDraw.ImageDraw, x1: int, y: int, x2: int, text: str, font, fill=(139, 69, 19)):
    segment = 12
    cur = x1
    while cur < x2:
        draw.line((cur, y, min(cur + segment, x2), y), fill=fill, width=2)
        cur += segment * 2
    head = 8
    draw.polygon(
        [(x2, y), (x2 - head * 2, y - head), (x2 - head * 2, y + head)],
        fill=fill,
    )
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    draw.rounded_rectangle((x1 + 12, y - 24, x1 + 20 + text_w, y - 2), radius=8, fill=(255, 255, 255))
    draw.text((x1 + 18, y - 23), text, font=font, fill=(70, 50, 30))


def main():
    width, height = 1680, 980
    image = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(image)

    title_font = load_font(34, bold=True)
    header_font = load_font(22, bold=True)
    text_font = load_font(18)
    small_font = load_font(16)

    draw.rounded_rectangle((30, 30, width - 30, height - 30), radius=24, outline=(204, 214, 221), width=2)
    draw.text((60, 50), "安防智能体 Agent 协作时序图", font=title_font, fill=(16, 24, 40))
    draw.text((60, 96), "工单编号：CV-安防智能体V1-需求分析与拆解任务工单", font=text_font, fill=(71, 85, 105))

    participants = [
        ("摄像头/视频源", 180, (71, 122, 180)),
        ("视频采集Agent", 470, (42, 157, 143)),
        ("检测Agent", 760, (230, 126, 34)),
        ("告警Agent", 1050, (192, 57, 43)),
        ("报告Agent", 1340, (142, 68, 173)),
        ("安全管理员", 1540, (52, 73, 94)),
    ]

    top_y = 150
    bottom_y = 900
    box_w = 170
    box_h = 56

    for label, x, color in participants:
        draw.rounded_rectangle((x - box_w // 2, top_y, x + box_w // 2, top_y + box_h), radius=18, fill=color)
        draw_centered_text(draw, (x - box_w // 2, top_y, x + box_w // 2, top_y + box_h), label, header_font, (255, 255, 255))
        draw.line((x, top_y + box_h + 10, x, bottom_y), fill=(180, 188, 196), width=2)
        dash_y = top_y + box_h + 10
        while dash_y < bottom_y:
            draw.line((x, dash_y, x, min(dash_y + 10, bottom_y)), fill=(180, 188, 196), width=2)
            dash_y += 20

    events = [
        ("视频流输入", 0, 1, "arrow"),
        ("抽帧并附加场景元数据", 1, 1, "self"),
        ("发送帧消息(frame/camera/scene/roi)", 1, 2, "arrow"),
        ("执行目标检测与安全帽识别", 2, 2, "self"),
        ("输出检测结果(detections/snapshot)", 2, 3, "return"),
        ("规则判断与重复告警抑制", 3, 3, "self"),
        ("发送实时告警", 3, 5, "return"),
        ("写入事件记录与截图", 3, 4, "return"),
        ("归档并更新日报摘要", 4, 4, "self"),
    ]

    y = 250
    step_gap = 72
    step_num = 1

    for text, src_idx, dst_idx, kind in events:
        src_x = participants[src_idx][1]
        dst_x = participants[dst_idx][1]
        draw.text((70, y - 10), f"{step_num:02d}", font=small_font, fill=(100, 116, 139))
        if kind == "arrow":
            draw_arrow(draw, src_x, y, dst_x, text, text_font)
        elif kind == "return":
            draw_return(draw, src_x, y, dst_x, text, text_font)
        else:
            loop_w = 170
            loop_h = 40
            draw.rounded_rectangle((src_x + 18, y - 18, src_x + 18 + loop_w, y - 18 + loop_h), radius=12, outline=(120, 120, 120), width=2)
            draw.line((src_x, y, src_x + 18, y), fill=(120, 120, 120), width=2)
            draw.line((src_x + 18 + loop_w, y, src_x + 18 + loop_w + 20, y), fill=(120, 120, 120), width=2)
            draw.polygon(
                [
                    (src_x + 18 + loop_w + 20, y),
                    (src_x + 18 + loop_w + 4, y - 8),
                    (src_x + 18 + loop_w + 4, y + 8),
                ],
                fill=(120, 120, 120),
            )
            draw.text((src_x + 30, y - 12), text, font=text_font, fill=(60, 60, 60))
        y += step_gap
        step_num += 1

    alt_top = 630
    alt_bottom = 860
    alt_left = participants[3][1] - 120
    alt_right = participants[5][1] + 80
    draw.rounded_rectangle((alt_left, alt_top, alt_right, alt_bottom), radius=18, outline=(220, 38, 38), width=3)
    draw.rounded_rectangle((alt_left + 18, alt_top - 20, alt_left + 180, alt_top + 18), radius=10, fill=(220, 38, 38))
    draw.text((alt_left + 42, alt_top - 12), "ALT: 触发风险", font=small_font, fill=(255, 255, 255))
    draw.text((alt_left + 24, alt_top + 24), "若检测到未戴安全帽，则告警Agent通知管理员并同步报告Agent。", font=text_font, fill=(120, 20, 20))
    draw.text((alt_left + 24, alt_top + 60), "若未达到规则阈值，则仅记录监测日志，不触发告警。", font=text_font, fill=(120, 20, 20))

    footer = "MVP 流程范围：施工现场 -> 未戴安全帽检测 -> 实时告警 -> 事件归档"
    draw.text((60, 925), footer, font=text_font, fill=(71, 85, 105))

    image.save(OUT)


if __name__ == "__main__":
    main()
