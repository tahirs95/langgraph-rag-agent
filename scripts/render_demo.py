"""Run the demo commands and render their real output as docs/demo.png.

Usage: uv run python scripts/render_demo.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
COMMANDS = [
    ["rag-agent", "ask", "Can I get a refund on a yearly plan?"],
    ["rag-agent", "ask", "What is the capital of Australia?"],
    ["rag-agent", "eval"],
]
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consola.ttf",
]
BG, FG, PROMPT, DIM = (24, 26, 33), (220, 223, 228), (120, 200, 140), (140, 146, 160)


def capture() -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = []
    for cmd in COMMANDS:
        shown = " ".join(f'"{c}"' if " " in c else c for c in cmd)
        lines.append(("prompt", f"$ {shown}"))
        result = subprocess.run(
            ["uv", "run", "--quiet", *cmd],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            sys.exit(f"command failed: {shown}\n{result.stderr}")
        lines.extend(("out", line) for line in result.stdout.rstrip().splitlines())
        lines.append(("out", ""))
    return lines


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def render(lines: list[tuple[str, str]], out: Path, scale: int = 2) -> None:
    font = load_font(14 * scale)
    pad, line_h = 20 * scale, 20 * scale
    width = max(int(font.getlength(text)) for _, text in lines) + 2 * pad
    height = len(lines) * line_h + 2 * pad + 24 * scale
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    for i, color in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        cx, cy, r = pad + i * 20 * scale, pad // 2 + 6 * scale, 6 * scale
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    y = pad + 24 * scale
    for kind, text in lines:
        color = PROMPT if kind == "prompt" else FG
        if text.startswith("   [") or text.strip().startswith('"'):
            color = DIM
        draw.text((pad, y), text, font=font, fill=color)
        y += line_h
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, optimize=True)


def main() -> None:
    out = ROOT / "docs" / "demo.png"
    render(capture(), out)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
