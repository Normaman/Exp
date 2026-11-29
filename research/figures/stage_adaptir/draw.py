"""Code-native diagrams of the IMPLEMENTED stage_adaptir model.

Run from the repo root: python -m research.figures.stage_adaptir.draw
Drawn from model.py/operators.py, not an illustration of proven effects.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from research.figures.adaptive_kernel_replacement.draw import box,text,arrow,canvas

OUT=Path(__file__).resolve().parent
GREEN='#358466'
PURPLE='#8964a6'
GRAY='#60778f'
ORANGE='#b97025'


def save(fig,name):
    for extension in ('png','svg'):
        fig.savefig(OUT/f'{name}.{extension}',dpi=140,facecolor='white')
    plt.close(fig)


def overview():
    fig,ax=canvas(2100,2120,'阶段式恢复重构：当前代码的完整 U 型网络',
        '蓝：保留已有结构／权重　绿：保留软频带　橙：替换或新增恢复算子　紫虚线：频带条件；无专家、无额外RGB恢复分支')
    left=[(150,75,'退化输入 X\nH × W × 3'),
          (290,65,'Patch Embedding：3×3 Conv\n3 → 48'),
          (420,95,'Encoder L1：H × W × 48\n4 × MDTA＋GDFN'),
          (580,55,'下采样：Conv＋PixelUnshuffle'),
          (725,110,'Encoder L2：H/2 × W/2 × 96\n4 × MDTA＋GDFN\n＋2个已有 Star 编码器块'),
          (950,55,'下采样：Conv＋PixelUnshuffle'),
          (1090,95,'Encoder L3：H/4 × W/4 × 192\n6 × MDTA＋GDFN'),
          (1350,55,'下采样：Conv＋PixelUnshuffle'),
          (1500,115,'Latent：H/8 × W/8 × 384\n8 × 原 MDTA＋GDFN')]
    for y,h,s in left:box(ax,65,y,480,h,s,'keep',14)
    for (y,h,_),(ny,_,_) in zip(left,left[1:]):arrow(ax,[(305,y+h),(305,ny)])
    box(ax,705,1730,400,125,
        '新 Fre1：H/8 × W/8 × 384\n保留软频带引导提取\nAFEM式恢复 → 特征＋条件C1','replace',14)
    arrow(ax,[(305,1615),(305,1792),(705,1792)])
    right=[
        (145,90,'输出3×3卷积：96 → 3\n预测RGB修正量＋原输入X → 恢复图像','keep'),
        (270,65,'保留 Refinement：H × W × 96\n4 × 原 MDTA＋GDFN','keep'),
        (380,110,'Decoder L1：H × W × 96\n局部恢复块 → 局部恢复块 → 原TKSA块 → 局部恢复块\n各块保留原GDFN／归一化／残差','replace'),
        (530,65,'阶段上下文：1 × RFEM\n单层Haar分解／重建＋7×7深度卷积','replace'),
        (640,75,'上采样：Conv＋PixelShuffle → Concat(E1)\n48＋48 → 96；本级没有1×1降通道','keep'),
        (760,100,'新 Fre3：H/2 × W/2 × 96\n保留软频带引导提取\nAFEM式恢复 → 特征＋条件C3','replace'),
        (905,100,'Decoder L2：H/2 × W/2 × 96\n6 × 局部恢复块\n替换原6个MDTA聚合，保留各自GDFN','replace'),
        (1045,65,'阶段上下文：1 × RFEM\n单层Haar分解／重建＋7×7深度卷积','replace'),
        (1150,75,'上采样 → Concat(E2) → 1×1 Conv\n96＋96 → 96通道','keep'),
        (1265,100,'新 Fre2：H/4 × W/4 × 192\n保留软频带引导提取\nAFEM式恢复 → 特征＋条件C2','replace'),
        (1410,100,'Decoder L3：H/4 × W/4 × 192\n6 × 局部恢复块\n替换原6个MDTA聚合，保留各自GDFN','replace'),
        (1550,65,'阶段上下文：1 × RFEM\n单层Haar分解／重建＋7×7深度卷积','replace'),
        (1655,75,'上采样 → Concat(E3) → 1×1 Conv\n192＋192 → 192通道','keep')]
    for y,h,s,kind in right:box(ax,1240,y,710,h,s,kind,13)
    for (y,h,_,_),(ny,nh,_,_) in zip(reversed(right),list(reversed(right))[1:]):
        arrow(ax,[(1595,y),(1595,ny+nh)])
    arrow(ax,[(1105,1792),(1195,1792),(1195,1692),(1240,1692)])
    # Skip routes terminate ONLY at the correct concatenation.
    for sy,route_y,ty,lane,label in [(467,350,677,1125,'E1 跳连'),
            (780,700,1187,1160,'E2 跳连'),(1137,1110,1692,1190,'E3 跳连')]:
        arrow(ax,[(545,sy),(660,sy),(660,route_y),(lane,route_y),(lane,ty),(1240,ty)],PURPLE)
        text(ax,815,route_y-24,label,12,PURPLE)
    # Explicit RGB bus to ALL three Fre modules; not a third recovery encoder.
    arrow(ax,[(545,187),(615,187),(615,1905),(1000,1905)],GREEN,True)
    for y,endpoint in [(1815,705),(1340,1240),(835,1240)]:
        arrow(ax,[(615,y),(endpoint,y)],GREEN,True)
    text(ax,620,1950,'绿色虚线：原退化RGB，仅作为三个Fre的引导输入',13,GREEN,ha='left')
    # Global image residual, distinct from the guide RGB bus.
    arrow(ax,[(545,175),(580,175),(580,110),(2020,110),(2020,190),(1950,190)],GRAY,True)
    text(ax,1680,97,'原输入X的图像级残差直连',11,GRAY)
    # Learned band conditions are aligned once, reused by every local block.
    box(ax,765,1440,315,95,'C1：插值上采样＋1×1\n384 → 192\n供D3全部局部恢复块','condition',13)
    arrow(ax,[(905,1730),(905,1535)],PURPLE,True)
    arrow(ax,[(1080,1487),(1240,1487)],PURPLE,True)
    box(ax,765,935,315,95,'C2：插值上采样＋1×1\n192 → 96\n供D2全部局部恢复块','condition',13)
    arrow(ax,[(1240,1285),(1110,1285),(1110,1115),(735,1115),(735,1030),(925,1030)],PURPLE,True)
    arrow(ax,[(1080,982),(1240,982)],PURPLE,True)
    box(ax,765,410,315,95,'C3：插值上采样＋1×1\n96 → 96\n供D1三个局部恢复块','condition',13)
    arrow(ax,[(1240,780),(1100,780),(1100,605),(735,605),(735,505),(925,505)],PURPLE,True)
    arrow(ax,[(1080,457),(1240,457)],PURPLE,True)
    box(ax,65,1990,1885,95,
        '共替换3个Fre交互＋15个解码MDTA聚合；保留1个TKSA与4个Refinement块。18处位置核恢复＝3处Fre＋15处解码。\n'
        'RFEM在三个解码阶段入口各执行一次，不是每块重复堆叠。保留结构不等于冻结：正式训练全部有效参数解冻。',
        'plain',14)
    save(fig,'01_network_u')


def fre_detail():
    fig,ax=canvas(2100,1570,'三个新 Fre 的内部结构：保留软频带，替换旧恢复交互',
        'Fre1／Fre2／Fre3使用相同结构、独立参数；输出既包括恢复特征，也包括下一解码阶段使用的频带条件。')
    box(ax,80,140,360,85,'原退化RGB X','keep',15)
    box(ax,80,285,360,95,'插值到当前特征尺度\n原conv1：3×3嵌入','soft',14)
    arrow(ax,[(260,225),(260,285)],GREEN)
    box(ax,80,445,360,155,'保留原软频带分析\nGAP预测整图截止参数\nFFT＋平滑互补掩码\n逆FFT后取幅值','soft',14)
    arrow(ax,[(260,380),(260,445)],GREEN)
    box(ax,650,435,390,90,'低频引导交叉注意力\nQ ← 低频引导；K/V ← S','soft',14)
    box(ax,650,625,390,90,'高频引导交叉注意力\nQ ← 高频引导；K/V ← S','soft',14)
    arrow(ax,[(440,490),(650,480)],GREEN)
    arrow(ax,[(440,560),(540,560),(540,670),(650,670)],GREEN)
    box(ax,1390,140,600,85,'当前恢复特征 S：B × C × h × w','keep',15)
    arrow(ax,[(1390,182),(1160,182),(1160,480),(1040,480)])
    arrow(ax,[(1160,480),(1160,670),(1040,670)])
    box(ax,650,825,390,100,'拼接 [L,H] → 1×1卷积\n生成局部条件 C\nB × C × h × w','condition',14)
    arrow(ax,[(845,525),(1100,525),(1100,790),(950,790),(950,825)],PURPLE)
    arrow(ax,[(845,715),(845,825)],PURPLE)
    text(ax,1280,735,'L/H已是引导提取后的特征\n不是严格纯净图像子带',12,GRAY)
    box(ax,1390,825,600,120,'AFEM式位置自适应恢复\nvalue＝S；current＝S；guidance＝C\n联合生成核／频谱增益，再按位置聚合S','replace',15)
    arrow(ax,[(1040,875),(1390,875)],PURPLE)
    arrow(ax,[(1690,225),(1690,825)])
    box(ax,1390,1035,600,80,'保留形状的1×1输出投影 P\n不是旧末端通道交叉注意力','replace',14)
    arrow(ax,[(1690,945),(1690,1035)])
    box(ax,1390,1210,600,100,'恢复输出：S′ = para1 × P(payload)＋para2 × S\n保留原para1／para2缩放接口','keep',14)
    arrow(ax,[(1690,1115),(1690,1210)])
    arrow(ax,[(1990,182),(2040,182),(2040,1260),(1990,1260)])
    box(ax,650,1210,390,100,'条件输出 C → 插值＋1×1对齐\n交给下一整个解码阶段\n本图不是新增RGB恢复分支','condition',14)
    arrow(ax,[(845,925),(845,1210)],PURPLE,True)
    box(ax,80,1040,425,220,
        '已移除的旧路径\n低频 → 全局通道门控 → 高频\n高频 → 空间门控 → 低频\n旧FreRefine\n旧末端channel_cross_agg',
        'remove',14)
    box(ax,80,1395,1910,105,
        '软频带没有取消：三个尺度均保留截止预测与原引导交叉注意力。变化在于“怎样执行恢复”，不是将高频等同退化。\n'
        '本实现每个Fre只有一套位置核恢复，不是低频／高频各生成一套双向动态核；以当前代码为准。',
        'plain',14)
    save(fig,'02_fre_detail')


def decoder_detail():
    fig,ax=canvas(2300,1900,'局部恢复块与 AFEM 式核频谱调制：实际计算路径',
        'D3共6块、D2共6块、D1有3块使用本结构；D1第3块保留原TKSA，不使用新位置核。')
    # Block path, with exact normalization and residual placement.
    box(ax,80,150,350,90,'当前特征 S\n来自阶段RFEM或上一块','keep',14)
    box(ax,80,325,350,80,'保留原 LN1','keep',15)
    arrow(ax,[(255,240),(255,325)])
    box(ax,80,500,350,110,'保留原MDTA的V投影\n1×1 Conv → DWConv3×3\n得到待聚合内容 V','keep',14)
    arrow(ax,[(255,405),(255,500)])
    box(ax,720,150,390,90,'本阶段对齐频带条件 C\n由前一个Fre输出','condition',14)
    box(ax,720,325,390,110,'条件编码：拼接[S,C]\n1×1 → GELU → DW3×3 → GELU\n不额外对S做LayerNorm','condition',14)
    arrow(ax,[(915,240),(915,325)],PURPLE)
    arrow(ax,[(430,195),(565,195),(565,380),(720,380)],PURPLE)
    box(ax,1330,245,390,105,'核生成头：1×1 Conv → 49\n逐位置残差核 ΔK_p\nK_p = I＋ΔK_p','replace',14)
    box(ax,1330,445,390,105,'增益生成头：1×1 Conv → 2\na_p = 1＋δa_p\n线性、可带符号；不是置信度','condition',14)
    arrow(ax,[(1110,360),(1215,360),(1215,297),(1330,297)],PURPLE)
    arrow(ax,[(1110,400),(1215,400),(1215,497),(1330,497)],PURPLE)
    box(ax,1880,245,340,105,'对7×7核做rFFT2\n不是对整幅特征做FFT','replace',14)
    arrow(ax,[(1720,297),(1880,297)])
    box(ax,1840,665,380,135,'按位置调制两个径向频率组\nK′_p = irFFT(FFT(K_p)\n× Σ_b a_p,b M_b)\n同位置各通道共享一个核','replace',14)
    arrow(ax,[(2050,350),(2050,665)])
    arrow(ax,[(1720,497),(1775,497),(1775,605),(1940,605),(1940,665)],PURPLE)
    box(ax,720,665,390,135,'用位置核 K′_p 聚合 V\n7×7邻域、replicate边界\n不再用MDTA的QK通道矩阵\n执行本块的恢复聚合','replace',14)
    arrow(ax,[(1840,730),(1110,730)])
    arrow(ax,[(430,555),(570,555),(570,730),(720,730)])
    box(ax,720,900,390,80,'保留原输出投影 P_O','keep',15)
    arrow(ax,[(915,800),(915,900)])
    box(ax,720,1070,390,85,'第1次残差：U = S＋P_O(payload)','keep',14)
    arrow(ax,[(915,980),(915,1070)])
    arrow(ax,[(155,240),(45,240),(45,1112),(720,1112)])
    box(ax,720,1260,390,90,'保留原 LN2 → GDFN','keep',15)
    arrow(ax,[(915,1155),(915,1260)])
    box(ax,720,1440,390,85,'第2次残差：输出 = U＋GDFN(LN2(U))','keep',13)
    arrow(ax,[(915,1350),(915,1440)])
    arrow(ax,[(1110,1112),(1195,1112),(1195,1482),(1110,1482)])
    box(ax,1400,980,820,145,
        '阶段RFEM：每个D3/D2/D1入口执行一次\n输入 → Haar分解为LL/LH/HL/HH\n各子带独立7×7深度卷积 → 逆Haar重建\n＋输入的7×7深度卷积路径 → 交给连续恢复块',
        'replace',14)
    box(ax,1400,1210,820,145,
        'spectral：主改进组\n两个增益分别作用于核频谱的两个径向组。\n每个位置可以改变恢复核的频率响应，\n但不自动知道哪些纹理或雨丝应被保留。',
        'replace',14)
    box(ax,1400,1420,820,145,
        'dynamic：匹配对照组\n同样生成动态核与两个增益，先对增益取均值。\nK′_p = Mean(a_p) × K_p；没有组间频率选择。\n参数量／训练预算相同，不能称严格等FLOPs。',
        'condition',14)
    box(ax,80,1675,2140,125,
        '单位核初始化不等于旧网络功能无损：新块已删除MDTA的Q/K关系计算，Fre也删除了旧聚合。必须先进行共同、有上限的迁移检查。\n'
        '核频谱图使用等价的完整核表达式；代码以单位核＋修正形式计算，避免初始化时FFT数值误差。\n'
        '以上为已实现结构，不是恢复性能或创新有效性的证明。',
        'plain',14)
    save(fig,'03_decoder_and_kernel')


if __name__=='__main__':
    overview();fre_detail();decoder_detail()
    print(OUT)
