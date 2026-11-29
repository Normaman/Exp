"""Code-native diagrams of the implemented adaptive_kernel package (not results)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

OUT=Path(__file__).resolve().parent
FONT=FontProperties(fname='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
INK='#18354b'
COLORS={'keep':('#eef4fb','#819ab4'),'replace':('#fff0dc','#da8b34'),
        'soft':('#e7f5ee','#489b7b'),'condition':('#f1eafa','#8a63b4'),
        'plain':('#ffffff','#b7c4d0'),'remove':('#fff0ef','#c27b79')}


def text(ax,x,y,value,size=13,color=INK,ha='center'):
    ax.text(x,y,value,fontproperties=FONT,fontsize=size,color=color,ha=ha,
            va='center',linespacing=1.5,zorder=5)


def box(ax,x,y,w,h,value,kind='keep',size=13):
    fill,edge=COLORS[kind]
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=12',
        facecolor=fill,edgecolor=edge,linewidth=1.7,zorder=3))
    text(ax,x+w/2,y+h/2,value,size)


def arrow(ax,points,color='#60778f',dashed=False):
    style='--' if dashed else '-'
    if len(points)>2:ax.plot(*zip(*points[:-1]),color=color,linewidth=1.8,linestyle=style,zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=14,
        linewidth=1.8,linestyle=style,color=color,zorder=2))


def canvas(w,h,title,subtitle):
    fig=plt.figure(figsize=(w/100,h/100),dpi=110,facecolor='white')
    ax=fig.add_axes((0,0,1,1));ax.set(xlim=(0,w),ylim=(h,0));ax.axis('off')
    text(ax,w/2,33,title,23)
    text(ax,w/2,76,subtitle,12,'#61758b')
    return fig,ax


def save(fig,name):
    for extension in ('png','svg'):fig.savefig(OUT/f'{name}.{extension}',dpi=140,facecolor='white')
    plt.close(fig)


def overview():
    fig,ax=canvas(2100,1650,'已实现改版：单尺度核频率调制替换（U形完整网络）',
        '起点：L2-Star 第25轮＋三尺度软频带＋单块TKSA；仅fre3载荷生成被替换。蓝：保留　绿：保留软频带　橙：新替换')
    left=[(140,60,'退化输入 x\nH × W × 3'),
          (250,60,'Patch Embedding：3×3 Conv\n3 → 48'),
          (350,100,'Encoder L1：H × W × 48\n4 × MDTA＋GDFN'),
          (500,50,'下采样 ×2：Conv＋PixelUnshuffle'),
          (620,100,'Encoder L2：H/2 × W/2 × 96\n前4块 MDTA＋GDFN，后2块已有 Star'),
          (790,50,'下采样 ×2：Conv＋PixelUnshuffle'),
          (920,100,'Encoder L3：H/4 × W/4 × 192\n6 × MDTA＋GDFN'),
          (1080,50,'下采样 ×2：Conv＋PixelUnshuffle'),
          (1240,110,'Latent：H/8 × W/8 × 384\n8 × MDTA＋GDFN')]
    for y,h,s in left:box(ax,80,y,460,h,s)
    for (y,h,_),(ny,_,_) in zip(left,left[1:]):arrow(ax,[(310,y+h),(310,ny)])
    box(ax,700,1240,350,110,'保留 Fre1\n软频带＋原频带交互\nH/8 × W/8 × 384','soft',13)
    arrow(ax,[(540,1295),(700,1295)])
    box(ax,1240,1240,600,80,'上采样 ×2：Conv＋PixelShuffle\n384 → 192','keep',13)
    arrow(ax,[(1050,1295),(1240,1295)])
    right=[(1135,65,'Concat(E3) → 1×1 Conv\n384 → 192 通道','keep'),
           (1000,95,'Decoder L3：H/4 × W/4 × 192\n6 × 原 MDTA＋GDFN','keep'),
           (900,60,'保留 Fre2：软频带＋原频带交互','soft'),
           (770,80,'上采样 ×2 → Concat(E2) → 1×1 Conv\n192 → 96 通道','keep'),
           (625,95,'Decoder L2：H/2 × W/2 × 96\n6 × 原 MDTA＋GDFN','keep'),
           (490,90,'新 Fre3：逐位置动态核＋核频率调制\n保留末端通道交叉注意力及 para1/para2\nH/2 × W/2 × 96','replace'),
           (375,70,'上采样 ×2 → Concat(E1)\n48＋48 → 96，不再降通道','keep'),
           (235,100,'Decoder L1：H × W × 96，共4块\n第1/2/4块：MDTA＋GDFN\n第3块：保留已有 TKSA＋GDFN','keep'),
           (150,50,'Refinement：4 × 原 MDTA＋GDFN','keep'),
           (105,35,'3×3 Conv → RGB 残差；＋原输入 x → 恢复图像','keep')]
    previous=1240
    for y,h,s,kind in right:
        box(ax,1240,y,600,h,s,kind,12)
        arrow(ax,[(1540,previous),(1540,y+h)])
        previous=y
    for sy,ty,lane,label in [(400,410,930,'E1'),(670,810,790,'E2'),(970,1167,620,'E3')]:
        arrow(ax,[(540,sy),(lane,sy),(lane,ty),(1240,ty)],'#9477ac')
        text(ax,(lane+1240)/2,ty-20,label+' 跳跃连接',11,'#8964a6')
    # Original RGB supplies only the TWO retained Fre modules, never new Fre3.
    arrow(ax,[(540,170),(580,170),(580,1395),(1930,1395),(1930,930),(1840,930)],'#489b7b',True)
    arrow(ax,[(875,1395),(875,1350)],'#489b7b',True)
    text(ax,1940,1070,'原RGB输入\n仅引导 Fre1 / Fre2',11,'#358466')
    arrow(ax,[(540,170),(600,170),(600,92),(1990,92),(1990,122),(1840,122)],'#60778f',True)
    text(ax,1955,535,'新 Fre3\n不再读取RGB',11,'#ab6727')
    box(ax,80,1450,1900,125,
        '这是已写入代码的结构图，不是效果证明；未移植 AdaptIR 的 RFEM 或最大池化主干。\n'
        '只替换 fre3：删除RGB软分频、两路频带引导交叉注意力和FreRefine；没有永久旧分支或新增第三编码器。\n'
        '两组：spectral（核频率选择）／dynamic（同参数量动态核＋局部整体增益）；共同迁移初始化，五任务统一L1，有效主干全解冻。',
        'plain',13)
    save(fig,'01_network_u')


def detail():
    fig,ax=canvas(2400,1600,'新 Fre3 内部流程：调节“恢复核”的频谱，而不是切分输入频谱',
        'h=H/2，w=W/2，C=96；两组实现具有相同参数形状。FFT仅作用于每个位置的7×7核；增益不是退化置信度。')
    box(ax,70,140,2260,95,
        '删除旧载荷生成路径：退化RGB → 缩放／投影 → 软高低二分 → 两路引导交叉注意力 → FreRefine\n'
        '保留：末端 channel_cross_agg，以及原 para1、para2。下图是 spectral 改进组的真实计算路径。',
        'remove',14)
    box(ax,70,370,320,110,'当前恢复特征 S\nB × C × h × w')
    box(ax,470,370,260,110,'逐位置 LayerNorm\n仅用于生成核与增益','condition',13)
    arrow(ax,[(390,425),(470,425)])
    box(ax,825,270,360,100,'1×1 Conv：C → 49\n预测逐位置核修正 ΔK','condition')
    box(ax,1260,270,350,100,'K_p = 单位脉冲＋ΔK_p\n每个位置一个7×7核\n同位置跨通道共享','replace',13)
    box(ax,1680,270,200,100,'对核做 rFFT2\n不是特征FFT','replace',13)
    arrow(ax,[(730,410),(775,410),(775,320),(825,320)],'#8a63b4')
    arrow(ax,[(1185,320),(1260,320)])
    arrow(ax,[(1610,320),(1680,320)])
    box(ax,825,525,360,100,'1×1 Conv：C → 2\n预测两张位置相关增益图','condition')
    box(ax,1260,525,350,100,'a_p = 2 × Sigmoid(logits)\n范围(0,2)，初始均为1\n不是纹理／退化分类','condition',13)
    arrow(ax,[(730,440),(775,440),(775,575),(825,575)],'#8a63b4')
    arrow(ax,[(1185,575),(1260,575)],'#8a63b4')
    box(ax,1970,350,360,150,'两个互补径向核频谱掩码\n按位置增益调节核频谱\nD′_p = D_p × Σ_n a_p,n M_n','replace',14)
    arrow(ax,[(1880,320),(1920,320),(1920,390),(1970,390)])
    arrow(ax,[(1610,575),(1910,575),(1910,455),(1970,455)],'#8a63b4')
    box(ax,1970,665,360,100,'irFFT2 → 最终动态核 K′_p\n保留有符号值，不取绝对值','replace',14)
    arrow(ax,[(2150,500),(2150,665)])
    box(ax,1970,930,360,110,'对原特征 S 做邻域聚合\n每位置使用自己的 K′_p\n不生成C×C动态核','replace',14)
    arrow(ax,[(2150,765),(2150,930)])
    # Raw features carry values directly; normalized features only condition.
    arrow(ax,[(230,480),(230,865),(2050,865),(2050,930)])
    text(ax,1690,840,'原 S 是待聚合内容；不是归一化后的条件',12)
    box(ax,1500,930,340,110,'1×1 输出投影\n得到恢复载荷 F','replace',14)
    arrow(ax,[(1970,985),(1840,985)])
    box(ax,930,930,420,110,'保留原通道交叉注意力\nQ ← 当前特征 S\nK / V ← 新恢复载荷 F','keep',14)
    arrow(ax,[(1500,985),(1350,985)])
    arrow(ax,[(135,480),(135,810),(1140,810),(1140,930)])
    text(ax,1140,785,'S 提供查询 Q',12)
    box(ax,300,930,470,110,'保留原恢复接口\nS′ = para1 × CA(S,F)＋para2 × S','keep',14)
    arrow(ax,[(930,985),(770,985)])
    arrow(ax,[(90,480),(90,1135),(535,1135),(535,1040)])
    text(ax,320,1160,'原 S 的缩放直连，不是新增旁路',12)
    box(ax,70,1250,1060,170,
        'spectral：改进组\n两组增益分别作用于核频谱的两个径向分组，再逆变换。\n'
        '观察：去雨／去噪结构与残留是否同时改善；\n关闭组间差异或打乱增益位置后，收益是否减弱。','replace',14)
    box(ax,1240,1250,1090,170,
        'dynamic：同容量对照组\n同样预测动态核和两个增益，但仅用增益均值整体缩放核。\n'
        'K′_p = Mean(a_p) × K_p；没有组间频率选择。\n仍有空间自适应，不能把它当成静态卷积对照。','condition',14)
    text(ax,1200,1490,
        '共同初始化：只拟合一次新算子，组增益固定为1，随后复制给两组；单位核不代表与原Fre无损等价。\n'
        '训练：最终RGB L1；推理：只需退化输入；图中未增加梯度损失、置信分支、专家或RFEM。',14)
    save(fig,'02_fre3_detail_and_control')


if __name__=='__main__':
    overview();detail();print(OUT)
