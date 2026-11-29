"""Export diagrams for the implemented invariant_encoder match arm; no model changes."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).resolve().parent
FONT = FontProperties(fname='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
COLORS = {'old': ('#edf3fa', '#8094ad'), 'new': ('#fff0dd', '#df8521'),
          'fusion': ('#e3f4ee', '#30886d'), 'plain': ('#ffffff', '#8094ad')}


def canvas(w, h, title, subtitle):
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=130, facecolor='white')
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.axis('off')
    label(ax, w / 2, 34, title, 22, '#162d46', 'bold')
    label(ax, w / 2, 73, subtitle, 12, '#52667c')
    return fig, ax


def label(ax, x, y, text, size=13, color='#20354c', weight='normal', ha='center'):
    ax.text(x, y, text, fontproperties=FONT, fontsize=size, color=color,
            weight=weight, ha=ha, va='center', linespacing=1.45, zorder=4)


def box(ax, x, y, w, h, text, kind='old', size=13):
    fill, edge = COLORS[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=12',
                              facecolor=fill, edgecolor=edge, linewidth=1.5, zorder=2))
    label(ax, x + w / 2, y + h / 2, text, size)


def arrow(ax, points, color='#60778f', dashed=False, width=1.7):
    if len(points) > 2:
        ax.plot(*zip(*points[:-1]), color=color, linewidth=width,
                linestyle='--' if dashed else '-', zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>',
                                mutation_scale=12, linewidth=width, color=color,
                                linestyle='--' if dashed else '-', zorder=1))


def save(fig, name):
    for suffix in ('png', 'svg'):
        fig.savefig(OUT / f'{name}.{suffix}', dpi=150, facecolor='white')
    plt.close(fig)


def overview():
    fig, ax = canvas(1720, 1260, '当前 match 版本：整体 U 型恢复网络',
        '橙色：本次编码器改动　绿色：沿用的三尺度空频融合　蓝灰色：继承模块；整网解冻，未启用旧聚合层除外')
    box(ax, 100, 110, 390, 58, '退化 RGB 图像 x：H × W × 3')
    box(ax, 100, 200, 390, 58, 'Patch Embedding：3×3 Conv → 48 通道')
    arrow(ax, [(295, 168), (295, 200)])
    box(ax, 100, 310, 390, 110, 'Encoder L1：H × W × 48\n3 × 原 Transformer Block\n第4块：结构匹配注意力＋原 GDFN', 'new')
    arrow(ax, [(295, 258), (295, 310)])
    box(ax, 155, 451, 280, 48, '下采样 ×2：Conv＋PixelUnshuffle', size=11)
    arrow(ax, [(295, 420), (295, 451)])
    box(ax, 100, 530, 390, 110, 'Encoder L2：H/2 × W/2 × 96\n5 × 原 Transformer Block\n第6块：结构匹配注意力＋原 GDFN', 'new')
    arrow(ax, [(295, 499), (295, 530)])
    box(ax, 155, 671, 280, 48, '下采样 ×2：Conv＋PixelUnshuffle', size=11)
    arrow(ax, [(295, 640), (295, 671)])
    box(ax, 100, 750, 390, 82, 'Encoder L3：H/4 × W/4 × 192\n6 × 原 MDTA＋GDFN Block')
    arrow(ax, [(295, 719), (295, 750)])
    box(ax, 155, 867, 280, 48, '下采样 ×2：Conv＋PixelUnshuffle', size=11)
    arrow(ax, [(295, 832), (295, 867)])
    box(ax, 100, 950, 390, 86, 'Latent：H/8 × W/8 × 384\n8 × 原 MDTA＋GDFN Block')
    arrow(ax, [(295, 915), (295, 950)])
    box(ax, 590, 950, 310, 86, 'Fre1：空频双向融合\nH/8 × W/8 × 384', 'fusion')
    arrow(ax, [(490, 993), (590, 993)])
    box(ax, 1000, 950, 420, 86, '上采样 ×2 → 192 通道\nConv＋PixelShuffle')
    arrow(ax, [(900, 993), (1000, 993)])

    # Every decoder row runs upwards: skip-concat -> blocks -> Fre -> upsample.
    box(ax, 1000, 862, 420, 49, 'Concat(E3) → 1×1 Conv：384 → 192', size=12)
    arrow(ax, [(1210, 950), (1210, 911)])
    arrow(ax, [(490, 791), (760, 791), (760, 886), (1000, 886)], '#9b7db7')
    label(ax, 669, 775, 'E3 跳跃连接', 11, '#8a669e')
    box(ax, 1000, 750, 420, 82, 'Decoder L3：H/4 × W/4 × 192\n6 × 原 MDTA＋GDFN Block')
    arrow(ax, [(1210, 862), (1210, 832)])
    box(ax, 1000, 666, 420, 55, 'Fre2：空频双向融合（192 通道）', 'fusion')
    arrow(ax, [(1210, 750), (1210, 721)])
    box(ax, 1000, 583, 420, 54, '上采样 ×2 → Concat(E2)\n1×1 Conv：192 → 96', size=12)
    arrow(ax, [(1210, 666), (1210, 637)])
    arrow(ax, [(490, 585), (850, 585), (850, 610), (1000, 610)], '#9b7db7')
    label(ax, 672, 568, 'E2 跳跃连接', 11, '#8a669e')
    box(ax, 1000, 476, 420, 78, 'Decoder L2：H/2 × W/2 × 96\n6 × 原 MDTA＋GDFN Block')
    arrow(ax, [(1210, 583), (1210, 554)])
    box(ax, 1000, 393, 420, 54, 'Fre3：空频双向融合（96 通道）', 'fusion')
    arrow(ax, [(1210, 476), (1210, 447)])
    box(ax, 1000, 310, 420, 54, '上采样 ×2 → Concat(E1)\n48＋48 → 96 通道（此处不降通道）', size=12)
    arrow(ax, [(1210, 393), (1210, 364)])
    arrow(ax, [(490, 365), (800, 365), (800, 337), (1000, 337)], '#9b7db7')
    label(ax, 673, 350, 'E1 跳跃连接', 11, '#8a669e')
    box(ax, 1000, 198, 420, 83, 'Decoder L1：H × W × 96\n4个块：第3块为已有 TKSA，其余为 MDTA\n所有块保留 GDFN', size=12)
    arrow(ax, [(1210, 310), (1210, 281)])
    box(ax, 1000, 111, 420, 58, 'Refinement：4 × MDTA＋GDFN → 3×3 Conv → RGB', size=12)
    arrow(ax, [(1210, 198), (1210, 169)])

    # Original input supplies all frequency guides and the final RGB residual.
    arrow(ax, [(490, 138), (530, 138), (530, 100), (1520, 100), (1520, 1090), (745, 1090), (745, 1036)], '#30886d', True)
    arrow(ax, [(1520, 693), (1420, 693)], '#30886d', True)
    arrow(ax, [(1520, 420), (1420, 420)], '#30886d', True)
    label(ax, 1560, 740, '原始图像 x\n分别缩放后\n供三个 Fre 使用', 12, '#30886d')
    box(ax, 1000, 1120, 420, 58, '恢复输出 = 网络 RGB 残差＋原始图像 x')
    arrow(ax, [(1420, 140), (1645, 140), (1645, 1150), (1420, 1150)])
    label(ax, 1630, 1000, 'RGB 残差', 11)
    arrow(ax, [(490, 138), (560, 138), (560, 1150), (1000, 1150)], '#a5aeb8', True)
    label(ax, 780, 1131, '输入图像的全局残差连接', 11, '#788695')
    label(ax, 860, 1220, '主干共有44个 Transformer Block：2处新匹配注意力＋1处已有TKSA＋41处MDTA；Fre内部交叉注意力另计。', 12)
    save(fig, '01_network_u')


def matching():
    fig, ax = canvas(1700, 800, '新增编码器模块：结构参考关系整理 Q/K，原 V 继续承载恢复信息',
        '放在 encoder_level1.3.attn 与 encoder_level2.5.attn；不是直接用空间注意力替换原通道聚合')
    box(ax, 40, 298, 190, 76, '归一化编码特征 U\n来自原 Block 的 LN')
    box(ax, 310, 135, 250, 88, '轻量结构编码器 C\n1×1投影＋残差局部处理', 'new')
    arrow(ax, [(230, 336), (265, 336), (265, 179), (310, 179)])
    box(ax, 650, 135, 360, 88, '8×8窗口 Qs / Ks 相似性\nSoftmax → 空间参考权重 A\n屏蔽自身与 padding', 'new', 12)
    arrow(ax, [(560, 179), (650, 179)])
    box(ax, 310, 298, 250, 76, '继承原 1×1 QKV 投影\n＋3×3深度卷积')
    arrow(ax, [(230, 336), (310, 336)])
    box(ax, 650, 298, 360, 92, "Q′ = (1-α)Q＋α A(Q)\nK′ = (1-α)K＋α A(K)\nα：前8轮从0升至固定0.25", 'new', 13)
    arrow(ax, [(560, 336), (650, 336)])
    arrow(ax, [(830, 223), (830, 298)], '#df8521')
    box(ax, 1090, 298, 250, 92, '原通道相关性\n分别归一化 Q′ 与 K′\nSoftmax(τ Q′K′^T)')
    arrow(ax, [(1010, 344), (1090, 344)])
    box(ax, 1410, 298, 245, 92, '按通道关系聚合原 V\n原输出投影\n注意力输出 O')
    arrow(ax, [(1340, 344), (1410, 344)])
    arrow(ax, [(560, 350), (600, 350), (600, 460), (1533, 460), (1533, 390)])
    label(ax, 1095, 440, 'V 保留原特征路径，不用结构描述子替代', 12)
    box(ax, 320, 565, 300, 78, '原 Block 输入 X＋O\n保留第一条残差连接')
    arrow(ax, [(1655, 344), (1680, 344), (1680, 510), (470, 510), (470, 565)])
    box(ax, 720, 565, 300, 78, 'LayerNorm → 原 GDFN')
    arrow(ax, [(620, 604), (720, 604)])
    box(ax, 1120, 565, 360, 78, '保留第二条残差连接\n输出到下一编码阶段／跳跃连接')
    arrow(ax, [(1020, 604), (1120, 604)])
    arrow(ax, [(620, 620), (670, 620), (670, 685), (1300, 685), (1300, 643)])
    label(ax, 850, 743, '默认 match 组只用最终重建 L1；不需要退化标签或干净图作为推理输入。', 13)
    save(fig, '02_encoder_matching')


def fusion():
    fig, ax = canvas(1700, 900, '沿用的 Fre1 / Fre2 / Fre3：空间—频带双分支，双向交叉注意力',
        '三个尺度采用相同流程、各自学习参数；此部分沿用已有模型，不属于本次新增编码器改动')
    box(ax, 40, 155, 240, 70, '当前恢复特征 S')
    box(ax, 40, 350, 240, 85, '原始退化图像 x\n缩放到当前尺度')
    box(ax, 355, 350, 255, 85, '投影＋FFT＋软掩码\n逆变换 → 低／高频引导', 'fusion', 12)
    arrow(ax, [(280, 392), (355, 392)])
    box(ax, 695, 350, 285, 85, '保留两路频带交叉注意力\n频带引导与 S 交互 → L / H', 'fusion', 12)
    arrow(ax, [(610, 392), (695, 392)])
    arrow(ax, [(280, 190), (310, 190), (310, 280), (640, 280), (640, 365), (695, 365)])
    box(ax, 1060, 350, 275, 85, '原 FreRefine 跨频带门控\n融合 L / H → 频带特征 F', 'fusion', 12)
    arrow(ax, [(980, 392), (1060, 392)])
    box(ax, 355, 155, 340, 70, '空间分支：S0 = S＋局部卷积处理(S)', 'fusion', 12)
    arrow(ax, [(280, 190), (355, 190)])
    box(ax, 790, 135, 430, 110, '空间检索频带：Q=S0，K/V=F\nS1 = S0＋CA(S0, F, F)\n局部3×3＋池化全局参考', 'fusion', 13)
    arrow(ax, [(695, 190), (790, 190)])
    arrow(ax, [(1198, 350), (1198, 285), (1005, 285), (1005, 245)], '#30886d')
    box(ax, 790, 520, 430, 110, '频带检索空间：Q=F，K/V=S0\nF1 = F＋CA(F, S0, S0)\n局部3×3＋池化全局参考', 'fusion', 13)
    arrow(ax, [(1198, 435), (1198, 475), (1090, 475), (1090, 520)], '#30886d')
    arrow(ax, [(680, 225), (680, 575), (790, 575)], '#30886d')
    box(ax, 1350, 520, 300, 110, 'Concat(S1, F1)\n1×1融合投影 → G', 'fusion')
    arrow(ax, [(1220, 575), (1350, 575)])
    arrow(ax, [(1220, 190), (1500, 190), (1500, 520)])
    box(ax, 1090, 727, 380, 80, '模块输出 = para1 ⊙ G＋para2 ⊙ S\n继续上采样与后续解码')
    arrow(ax, [(1500, 630), (1500, 767), (1470, 767)])
    arrow(ax, [(40, 190), (20, 190), (20, 767), (1090, 767)])
    label(ax, 850, 853, '两条交叉更新都读取交换前的 S0 与 F；完全启用后，原 channel_cross_agg 不再执行。', 12)
    save(fig, '03_spatial_frequency_fusion')


if __name__ == '__main__':
    overview()
    matching()
    fusion()
    print(OUT)
