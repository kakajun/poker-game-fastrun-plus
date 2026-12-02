"""把牌库雪碧图的白色背景抠成透明。

雪碧图里每张牌是白底上的圆角牌，圆角外侧那圈白色铺到深色桌布上会漏白点。
牌面内部的白与外部白被牌的深色描边隔开，所以从每格的四条边做一次连通填充，
只把「与格子边界连通的近白像素」变透明，牌面内部的白色保持不动。

用法：python scripts/make-sprite-alpha.py
输出：front/src/assets/cards-sprite.webp
"""
from collections import deque
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "front/src/assets/cards-sprite.jpg"
DST = ROOT / "front/src/assets/cards-sprite.webp"

CELL_W, CELL_H = 116, 159
STEP_X, STEP_Y = 118, 161
PAD_X, PAD_Y = 2, 2
COLS, ROWS = 13, 5
# 判定「白」的阈值：三通道都大于它才算背景白（牌面深色描边远低于此值）
WHITE = 196
# 羽化区间：纯白全透明，越接近描边越不透明，圆角边缘不会出现硬锯齿
FEATHER_FROM, FEATHER_TO = 240, 196

src = Image.open(SRC).convert("RGB")
out = Image.new("RGBA", src.size, (0, 0, 0, 0))
px_src = src.load()
px_out = out.load()

for row in range(ROWS):
    for col in range(COLS):
        x0 = PAD_X + col * STEP_X
        y0 = PAD_Y + row * STEP_Y
        # 局部亮度
        white = [[False] * CELL_W for _ in range(CELL_H)]
        for y in range(CELL_H):
            for x in range(CELL_W):
                r, g, b = px_src[x0 + x, y0 + y]
                if min(r, g, b) >= WHITE:
                    white[y][x] = True

        # 从四条边的白色像素出发做 BFS，只吃与边界连通的那一片
        seen = [[False] * CELL_W for _ in range(CELL_H)]
        q = deque()
        for x in range(CELL_W):
            for y in (0, CELL_H - 1):
                if white[y][x] and not seen[y][x]:
                    seen[y][x] = True
                    q.append((x, y))
        for y in range(CELL_H):
            for x in (0, CELL_W - 1):
                if white[y][x] and not seen[y][x]:
                    seen[y][x] = True
                    q.append((x, y))
        while q:
            x, y = q.popleft()
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < CELL_W and 0 <= ny < CELL_H and not seen[ny][nx] and white[ny][nx]:
                    seen[ny][nx] = True
                    q.append((nx, ny))

        for y in range(CELL_H):
            for x in range(CELL_W):
                r, g, b = px_src[x0 + x, y0 + y]
                if seen[y][x]:
                    lum = min(r, g, b)
                    span = FEATHER_FROM - FEATHER_TO
                    alpha = int(max(0.0, min(255.0, (FEATHER_FROM - lum) / span * 255)))
                    px_out[x0 + x, y0 + y] = (r, g, b, alpha)
                else:
                    px_out[x0 + x, y0 + y] = (r, g, b, 255)

out.save(DST, "WEBP", quality=92, method=6)

# 再走两遍：
# 1) 原图牌边有 2px 左右的浅灰描边，抠掉白底后这圈灰仍在，深色桌布上看着像白边。
#    把透明区外扩 EAT 像素，把这圈灰一起吃掉；
# 2) 再把「紧挨透明区的不透明像素」压成深灰，补回一圈干净的细描边。
W, H = out.size
px = out.load()


def neighbours(x, y):
    if x > 0:
        yield x - 1, y
    if x + 1 < W:
        yield x + 1, y
    if y > 0:
        yield x, y - 1
    if y + 1 < H:
        yield x, y + 1


EAT = 2
for _ in range(EAT):
    eat = [
        (x, y)
        for y in range(H)
        for x in range(W)
        if px[x, y][3] > 32 and any(px[nx, ny][3] <= 32 for nx, ny in neighbours(x, y))
    ]
    for x, y in eat:
        px[x, y] = px[x, y][:3] + (0,)

EDGE = (38, 38, 44, 255)
edge_pts = [
    (x, y)
    for y in range(H)
    for x in range(W)
    if px[x, y][3] > 32 and any(px[nx, ny][3] <= 32 for nx, ny in neighbours(x, y))
]
for x, y in edge_pts:
    px[x, y] = EDGE

out.save(DST, "WEBP", quality=92, method=6)

total = src.size[0] * src.size[1]
transparent = sum(1 for y in range(out.size[1]) for x in range(out.size[0]) if px[x, y][3] == 0)
print(f"wrote {DST}  {DST.stat().st_size/1024:.0f} KB")
print(f"全透明像素: {transparent/total*100:.1f}%  描边像素: {len(edge_pts)}")
