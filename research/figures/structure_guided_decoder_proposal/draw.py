"""Render a proposed architecture, not an implemented or trained model."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
FONT = FontProperties(fname='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
INK = '#18354b'
COLORS = {'keep': ('#eef4fb', '#819ab4'),
          'replace': ('#fff0dc', '#da8b34'),
          'state': ('#f1eafa', '#8a63b4'),
          'soft': ('#e7f5ee', '#489b7b'),
          'plain': ('#ffffff', '#b7c4d0')}


def text(ax, x, y, s, size=13, color=INK, ha='center'):
    ax.text(x, y, s, fontproperties=FONT, fontsize=size, color=color,
            ha=ha, va='center', linespacing=1.45, zorder=5)


def box(ax, x, y, w, h, s, kind='keep', size=13):
    fill, edge = COLORS[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle='round,pad=0,rounding_size=12', facecolor=fill,
        edgecolor=edge, linewidth=1.6, zorder=3))
    text(ax, x+w/2, y+h/2, s, size)


def arrow(ax, points, color='#60778f', dashed=False, width=1.8):
    style = '--' if dashed else '-'
    if len(points)>2:
        ax.plot(*zip(*points[:-1]), color=color, linewidth=width,
                linestyle=style, zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1],
        arrowstyle='-|>', mutation_scale=13, linewidth=width,
        linestyle=style, color=color, zorder=2))


def canvas(w, h, title, subtitle):
    fig = plt.figure(figsize=(w/100, h/100), dpi=120, facecolor='white')
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0,w), ylim=(h,0)); ax.axis('off')
    text(ax, w/2, 37, title, 23)
    text(ax, w/2, 78, subtitle, 12, '#61758b')
    return fig, ax


def save(fig, name):
    for extension in ('png', 'svg'):
        fig.savefig(OUT/f'{name}.{extension}', dpi=150, facecolor='white')
    plt.close(fig)


def overview():
    fig, ax = canvas(2000, 1630, '拟议改版：结构匹配—恢复载荷解耦的多尺度解码器',
        '方案图，尚未实现或训练；蓝：保留　绿：已有软频带　橙：替换交互　紫虚线：轻量结构状态，不是第三套编码器')
    # Native encoder and latent. Star blocks stay at the existing L2 positions.
    left = [
        (185,65,'退化输入 x\nH × W × 3'),
        (300,65,'Patch Embedding\n3×3 Conv：3 → 48'),
        (435,105,'Encoder L1：H × W × 48\n4 × MDTA＋GDFN'),
        (595,52,'下采样 ×2：Conv＋PixelUnshuffle'),
        (700,115,'Encoder L2：H/2 × W/2 × 96\n前4块原结构＋后2块已有 Star 块'),
        (870,52,'下采样 ×2：Conv＋PixelUnshuffle'),
        (975,105,'Encoder L3：H/4 × W/4 × 192\n6 × MDTA＋GDFN'),
        (1140,52,'下采样 ×2：Conv＋PixelUnshuffle'),
        (1270,110,'Latent：H/8 × W/8 × 384\n8 × MDTA＋GDFN')]
    for y,h,s in left:box(ax,80,y,440,h,s)
    for (y,h,_),(ny,_,_) in zip(left,left[1:]):
        arrow(ax,[(300,y+h),(300,ny)])
    box(ax,690,1270,370,110,'Fre1*：结构条件化频带融合\nH/8 × W/8 × 384\n产生恢复特征与结构状态 R1','replace',12)
    arrow(ax,[(520,1325),(690,1325)])
    box(ax,1240,1270,490,75,'上采样 ×2\n恢复特征与 R1 分别对齐至 H/4',size=12)
    arrow(ax,[(1060,1305),(1240,1305)])
    arrow(ax,[(1060,1350),(1175,1350),(1175,1330),(1240,1330)],'#8a63b4',True)
    # Right arm: bottom-to-top, preserving native order of Fre and decoder.
    right=[
        (1170,60,'Concat(E3) → 1×1 Conv\n384 → 192 通道','keep'),
        (1030,100,'Decoder L3*：H/4 × W/4 × 192\n6 × 结构条件化注意力＋原 GDFN\nR1 对齐后逐块更新为 R2','replace'),
        (935,60,'Fre2*：结构条件化频带融合\n更新恢复特征与 R2','replace'),
        (820,75,'上采样 ×2 → Concat(E2) → 1×1 Conv\n192 → 96；结构状态同步对齐','keep'),
        (680,100,'Decoder L2*：H/2 × W/2 × 96\n6 × 结构条件化注意力＋原 GDFN\n逐块更新结构状态 R3','replace'),
        (585,60,'Fre3*：结构条件化频带融合\n更新恢复特征与 R3','replace'),
        (470,75,'上采样 ×2 → Concat(E1)\n48＋48 → 96；结构状态同步对齐','keep'),
        (325,105,'Decoder L1*：H × W × 96\n4块均使用结构条件化 Q/K＋原 GDFN\n第3块保留已有 TKSA 稀疏规则；更新 R4','replace'),
        (225,60,'Refinement：4 × 原 MDTA＋GDFN（首版保留）','keep'),
        (120,65,'3×3 输出卷积 → RGB 残差\n恢复输出 = RGB 残差＋输入 x','keep')]
    for y,h,s,k in right:box(ax,1240,y,490,h,s,k,12)
    # Feature flow up the decoder arm.
    prior_top=1270
    for y,h,_,_ in right:
        arrow(ax,[(1485,prior_top),(1485,y+h)])
        prior_top=y
    # A narrow state path follows the decoder, not an independent image branch.
    for bottom,top in [(1270,1230),(1170,1130),(1030,995),(935,895),
                       (820,780),(680,645),(585,545),(470,430)]:
        arrow(ax,[(1270,bottom),(1270,top)],'#8a63b4',True)
    # Native encoder skips remain content-bearing, not declared clean structures.
    for sy,ty,lane,label in [(487,507,800,'E1'),(757,857,900,'E2'),(1027,1200,600,'E3')]:
        arrow(ax,[(520,sy),(lane,sy),(lane,ty),(1240,ty)],'#9b83b5')
        text(ax,lane+85,ty-18,label+' 跳跃连接',11,'#8964a6')
    # Original image supplies each soft-band extractor and the output residual.
    arrow(ax,[(520,205),(1860,205),(1860,1420),(875,1420),(875,1380)],'#489b7b',True)
    arrow(ax,[(1860,965),(1730,965)],'#489b7b',True)
    arrow(ax,[(1860,615),(1730,615)],'#489b7b',True)
    arrow(ax,[(1860,205),(1860,152),(1730,152)],'#489b7b',True)
    text(ax,1900,1090,'原输入 x\n供三个尺度\n软频带提取\n及最终残差',11,'#358466')
    box(ax,690,1450,1040,115,
        '保留：编码器、Star、Latent、跳连、采样、GDFN、Refinement、三尺度软频带提取\n'
        '替换：三个 Fre 的 FreRefine＋末端聚合，以及 D3/D2/D1 共16块的关系估计接口\n'
        '目标版范围，不是要求一次随机替换；迁移初始化、分组消融与结构监督另行验证',
        'plain',12)
    save(fig,'01_network_u_proposal')


def interaction():
    fig, ax=canvas(2000,1400,'改动细节：同一结构状态，指导频带融合与后续解码',
        '保留通道注意力计算形式；并非空间 N×N 全局检索。R 是学习中的结构匹配表征，不保证天然干净。')
    text(ax,90,133,'A. 替换三个 Fre 内的交互；每个尺度独立参数、统一机制',17,ha='left')
    box(ax,65,190,350,80,'当前恢复特征 S_s\n来自当前瓶颈／解码阶段')
    box(ax,65,320,350,80,'上一阶段结构状态\n上采样＋通道投影后的 R_prev','state')
    box(ax,500,205,390,120,'结构状态更新 U_s\n结合当前 S_s 与对齐 R_prev\n首个尺度仅用当前 S_s','state')
    arrow(ax,[(415,230),(500,245)],'#8a63b4')
    arrow(ax,[(415,360),(455,360),(455,290),(500,290)],'#8a63b4')
    box(ax,990,225,280,80,'R_s → Q / K\n沿空间维归一化','state')
    arrow(ax,[(890,265),(990,265)],'#8a63b4')
    box(ax,65,500,350,90,'退化输入 x 按当前尺度缩放\n已有软频带提取：L_s、H_s','soft')
    box(ax,500,475,390,130,'保留原频带引导交叉注意力\nL_s、H_s 分别查询当前 S_s\n得到频带恢复载荷 F_l、F_h')
    arrow(ax,[(415,545),(500,545)])
    arrow(ax,[(415,245),(440,245),(440,440),(695,440),(695,475)])
    box(ax,990,500,280,80,'Concat(F_l, F_h)\n投影生成 V','replace')
    arrow(ax,[(890,540),(990,540)])
    box(ax,1375,315,310,150,'结构条件化聚合\nA = Softmax(τ Q K^T)\nZ = A V','replace')
    arrow(ax,[(1270,265),(1320,265),(1320,355),(1375,355)],'#8a63b4')
    arrow(ax,[(1270,540),(1320,540),(1320,425),(1375,425)])
    box(ax,1760,330,190,120,'输出投影\n接回恢复接口\n输出 S_s′ 与 R_s','replace',12)
    arrow(ax,[(1685,390),(1760,390)])
    arrow(ax,[(270,190),(270,165),(1845,165),(1845,330)])
    text(ax,1530,493,'替代原 FreRefine 门控＋末端聚合\n不是在旧交互后继续叠加一套模块',12,'#ab6727')
    text(ax,93,680,'B. 后续解码块：关系由结构状态决定，内容仍由当前恢复特征携带',17,ha='left')
    box(ax,65,750,320,85,'恢复特征 T\n保留原 LayerNorm')
    box(ax,65,930,320,85,'来自前一 Fre／解码块\n的结构状态 R','state')
    box(ax,470,900,350,110,'轻量结构状态更新\nR′ = U(T, R)\n向后续块继续传递','state')
    arrow(ax,[(385,972),(470,950)],'#8a63b4')
    arrow(ax,[(250,835),(250,865),(645,865),(645,900)],'#8a63b4')
    box(ax,915,925,260,70,'R′ 生成 Q / K','state')
    arrow(ax,[(820,950),(915,960)],'#8a63b4')
    box(ax,915,755,260,70,'归一化 T 生成 V','keep')
    arrow(ax,[(385,790),(915,790)])
    box(ax,1270,800,300,180,'结构条件化注意力\n普通块：原通道注意力形式\n已有 TKSA 块：保留稀疏规则\n二者都改变 Q/K 的来源','replace',12)
    arrow(ax,[(1175,790),(1220,790),(1220,840),(1270,840)])
    arrow(ax,[(1175,960),(1220,960),(1220,930),(1270,930)],'#8a63b4')
    box(ax,1660,810,290,165,'输出投影＋原残差\n原 LayerNorm＋GDFN＋残差\n输出恢复特征 T′','keep',12)
    arrow(ax,[(1570,880),(1660,880)])
    arrow(ax,[(225,750),(225,715),(1805,715),(1805,810)])
    arrow(ax,[(645,1010),(645,1080),(1805,1080)],'#8a63b4',True)
    text(ax,1250,1110,'结构状态继续流向下一块／下一尺度；不作为额外 RGB 输出分支',12,'#8a63b4')
    box(ax,65,1190,1885,130,
        '与旧结构的区别：不只按频带响应强弱调制，而是让结构匹配关系控制恢复载荷聚合。\n'
        '必须验证：关系分支确实影响输出；结构误差下降且雨噪残留不增；关闭／打乱结构状态会破坏收益。\n'
        '四组消融：当前结构／只改频带交互／只改解码关系／两者协同。训练与推理均不依赖退化类别标签。',
        'plain',13)
    save(fig,'02_interaction_proposal')


if __name__=='__main__':
    overview();interaction()
    print(OUT)
