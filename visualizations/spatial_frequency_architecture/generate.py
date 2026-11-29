"""Draw the actual joint/dual models without changing fingerprinted model code."""
from pathlib import Path
import json
import hashlib
import math
import sys
import textwrap

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib import font_manager
import torch
from experiments.spatial_frequency.model import AdaIR

OUT=Path(__file__).resolve().parent
FONT_FILE='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'
font_manager.fontManager.addfont(FONT_FILE)
FONT=FontProperties(fname=FONT_FILE).get_name()
plt.rcParams.update({'font.family':FONT,'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False})
BLUE='#e8f1ff';GREEN='#e7f5ed';ORANGE='#fff0ce';PURPLE='#f0e6fa';GRAY='#eeeeef';DARK='#243349'
pages=[];manifest={'stages':[],'diagrams':[],'source_files':{},'scope':'joint and dual arms; trained single TKSA donor; not all-decoder TKSA experiment'}
for path in [ROOT/'experiments/spatial_frequency/model.py',ROOT/'experiments/spatial_frequency/operators.py',
             ROOT/'experiments/soft_tksa/model.py',ROOT/'net/model_original.py',ROOT/'net/model_cart.py']:
    manifest['source_files'][str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()


class Draw:
    def __init__(self,w,h,title,subtitle='',figwidth=16):
        self.w,self.h=w,h
        self.fig,self.ax=plt.subplots(figsize=(figwidth,figwidth*h/w))
        self.ax.set_xlim(-2,w+2);self.ax.set_ylim(h+3,-9);self.ax.axis('off')
        self.ax.set_title(title+'\n'+subtitle,fontsize=15,pad=14,color=DARK)
        self.fig.subplots_adjust(left=.02,right=.98,bottom=.015,top=.95)

    def box(self,x,y,w,h,label,color=GREEN,size=8,border='#61738a',weight='normal',dash=False):
        patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.2,rounding_size=0.8',
            facecolor=color,edgecolor=border,linewidth=.9,linestyle='--' if dash else '-')
        self.ax.add_patch(patch)
        self.ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=size,color=DARK,fontweight=weight)
        return dict(top=(x+w/2,y),bottom=(x+w/2,y+h),left=(x,y+h/2),right=(x+w,y+h/2),center=(x+w/2,y+h/2))

    def line(self,points,color='#445872',dash=False,width=1.05,label=None):
        points=list(points)
        if len(points)>2:
            self.ax.plot([p[0] for p in points[:-1]],[p[1] for p in points[:-1]],color=color,linewidth=width,
                         linestyle='--' if dash else '-',zorder=1)
        arrow=FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=9,
                              color=color,linewidth=width,linestyle='--' if dash else '-',zorder=2)
        self.ax.add_patch(arrow)
        if label:
            a,b=points[len(points)//2-1:len(points)//2+1]
            self.ax.text((a[0]+b[0])/2,(a[1]+b[1])/2-1,label,fontsize=7,color=color,
                         ha='center',bbox=dict(facecolor='white',edgecolor='none',pad=.4))

    def text(self,x,y,label,size=8,ha='left',color=DARK):
        self.ax.text(x,y,label,fontsize=size,ha=ha,va='top',color=color)

    def save(self,name):
        self.fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
        self.fig.savefig(OUT/(name+'.png'),dpi=150,bbox_inches='tight')
        pages.append((name,self.fig));manifest['diagrams'].append(name)


def stage(d,model,name,x,y,w,h,up=False):
    blocks=getattr(model,name);n=len(blocks);rows=math.ceil(n/2)
    first=blocks[0];c=first.attn.qkv.in_channels;heads=first.attn.num_heads
    frozen=name.startswith('encoder_')
    d.box(x,y,w,h,'',BLUE if frozen else '#f6fbf7',border='#9bafc7')
    d.text(x+w/2,y+.4,f'{name}  |  C={c}, heads={heads}',8,ha='center')
    bh=(h-5)/rows-1;bw=(w-3)/2
    ports=[]
    for i,block in enumerate(blocks):
        row,col=divmod(i,2)
        if row%2:col=1-col
        yy=y+3.6+((rows-1-row) if up else row)*(bh+1)
        xx=x+.8+col*(bw+1.1)
        kind='TKSA' if block.attn.__class__.__name__=='SparseChannelAttention' else 'MDTA'
        label=f'{name}.{i}\nLN1 → {kind} → 加输入\nLN2 → GDFN → 加前态'
        port=d.box(xx,yy,bw,bh,label,ORANGE if kind=='TKSA' else BLUE if frozen else GREEN,size=6.15)
        ports.append(port)
        manifest['stages'].append(dict(diagram_arm=d.arm,stage=name,index=i,channels=c,heads=heads,
            attention=kind,gdfn_hidden=block.ffn.project_out.in_channels))
    for i in range(len(ports)-1):
        a,b=ports[i],ports[i+1]
        if i//2==(i+1)//2:
            left_to_right=a['center'][0]<b['center'][0]
            d.line([a['right' if left_to_right else 'left'],b['left' if left_to_right else 'right']],width=.7)
        else:d.line([a['top' if up else 'bottom'],b['bottom' if up else 'top']],width=.7)
    top=(x+.3,y);bottom=(x+w/2,y+h)
    if up:
        d.line([bottom,ports[0]['bottom']],width=.7)
        d.line([ports[-1]['top'],(ports[-1]['top'][0],y+3),(x+.3,y+3),top],width=.7)
    else:
        d.line([top,(x+.3,ports[0]['left'][1]),ports[0]['left']],width=.7)
        d.line([ports[-1]['bottom'],bottom],width=.7)
    return dict(top=top,bottom=bottom,left=(x,y+h/2),right=(x+w,y+h/2))


def overview(arm):
    torch.manual_seed(42);model=AdaIR(configuration='spatial_frequency_'+arm)
    route='联合 Q/K 空频交互' if arm=='joint' else '空间／频带双分支交互'
    d=Draw(151,250,'完整 U 型网络：'+route,
           '44个 TransformerBlock 全部逐块列出；三频率模块在 H/8、H/4、H/2；输入为 B×3×H×W',figwidth=20)
    d.arm=arm
    x=d.box(6,3,29,6,'退化 RGB 图像 X\nB×3×H×W',BLUE)
    patch=d.box(6,15,29,7,'Patch Embedding\nConv3×3：3→48',BLUE)
    d.line([x['bottom'],patch['top']])
    enc1=stage(d,model,'encoder_level1',5,30,33,22)
    enc2=stage(d,model,'encoder_level2',5,88,33,28)
    enc3=stage(d,model,'encoder_level3',5,151,33,28)
    latent=stage(d,model,'latent',11,208,42,30)
    d.line([patch['bottom'],enc1['top']])
    down1=d.box(10,63,23,9,'down1_2\nConv3×3：48→24\nPixelUnshuffle2 → 96',BLUE,7)
    down2=d.box(10,128,23,9,'down2_3\nConv3×3：96→48\nPixelUnshuffle2 → 192',BLUE,7)
    down3=d.box(10,190,23,9,'down3_4\nConv3×3：192→96\nPixelUnshuffle2 → 384',GREEN,7)
    for a,b,c in [(enc1,down1,enc2),(enc2,down2,enc3),(enc3,down3,latent)]:
        d.line([a['bottom'],b['top']]);d.line([b['bottom'],c['top']])
    dec3=stage(d,model,'decoder_level3',79,151,35,28,True)
    dec2=stage(d,model,'decoder_level2',79,88,35,28,True)
    dec1=stage(d,model,'decoder_level1',79,30,35,22,True)
    refine=stage(d,model,'refinement',79,3,35,22,True)
    fre1=d.box(64,212,36,14,f'fre1：{route}\n384通道，4头，H/8×W/8\n软分频→双频带CA→FreRefine\n→新聚合→para1/para2残差',PURPLE,7)
    fre2=d.box(79,141,35,7,'fre2：'+('联合Q/K' if arm=='joint' else '双分支')+'\n192通道，4头，H/4×W/4',PURPLE,7)
    fre3=d.box(79,78,35,7,'fre3：'+('联合Q/K' if arm=='joint' else '双分支')+'\n96通道，4头，H/2×W/2',PURPLE,7)
    up4=d.box(82,193,27,8,'up4_3：Conv3×3 384→768\nPixelShuffle2 → 192',GREEN,7)
    up3=d.box(82,130,27,8,'up3_2：Conv3×3 192→384\nPixelShuffle2 → 96',GREEN,7)
    up2=d.box(82,67,27,8,'up2_1：Conv3×3 96→192\nPixelShuffle2 → 48',GREEN,7)
    cat3=d.box(79,182,35,9,'Concat：192+192=384\nreduce_chan_level3：Conv1×1 384→192',GREEN,7)
    cat2=d.box(79,119,35,9,'Concat：96+96=192\nreduce_chan_level2：Conv1×1 192→96',GREEN,7)
    cat1=d.box(79,56,35,8,'Concat：48+48=96\n此处没有降维卷积',GREEN,7)
    d.line([latent['bottom'],(32,244),(82,244),fre1['bottom']])
    d.line([fre1['top'],(82,205),up4['bottom']])
    for up,cat,dec in [(up4,cat3,dec3),(up3,cat2,dec2),(up2,cat1,dec1)]:
        d.line([up['top'],cat['bottom']]);d.line([cat['top'],dec['bottom']])
    d.line([dec3['top'],fre2['bottom']]);d.line([fre2['top'],up3['bottom']])
    d.line([dec2['top'],fre3['bottom']]);d.line([fre3['top'],up2['bottom']])
    d.line([dec1['top'],refine['bottom']])
    for e,cat,y in [(enc1,cat1,60),(enc2,cat2,123.5),(enc3,cat3,186.5)]:
        point=e['bottom'];d.ax.plot(*point,'o',markersize=3,color='#228861')
        d.line([point,(43,point[1]),(43,y),cat['left']],color='#228861',width=1.4,label='跳跃连接')
    d.line([x['right'],(59,6),(59,219),fre1['left']],color='#4576c4',dash=True)
    d.line([(59,144.5),fre2['left']],color='#4576c4',dash=True)
    d.line([(59,81.5),fre3['left']],color='#4576c4',dash=True)
    for point in [(59,144.5),(59,81.5)]:d.ax.plot(*point,'o',markersize=3,color='#4576c4')
    d.text(60,95,'原始图像引导\n每尺度各自Resize\n并非上尺度频谱传递',7,color='#4576c4')
    output=d.box(120,3,27,8,'输出 Conv3×3\n96→3：预测图像残差 R',GREEN,7)
    add=d.box(122,19,24,7,'全局残差加法\nY = X + R',ORANGE,8)
    restored=d.box(122,33,24,8,'恢复图像 Y\nB×3×H×W',GREEN,8)
    d.line([refine['top'],(96.5,-1),(133.5,-1),output['top']])
    d.line([output['bottom'],add['top']]);d.line([add['bottom'],restored['top']])
    d.line([x['top'],(20.5,-5),(150,-5),(150,22.5),add['right']],color='#a46432',width=1.3,label='原图残差')
    for y,label in [(39,'H×W'),(97,'H/2×W/2'),(160,'H/4×W/4'),(224,'H/8×W/8')]:d.text(0,y,label,7,ha='right')
    d.text(118,61,'图例与核对\n蓝：冻结的编码器结构\n绿：保留、可训练的恢复结构\n橙：已训练TKSA／残差加法\n紫：本次三尺度空频交互\n\nTKSA仅在 decoder_level1.2\n其余43个块仍为MDTA\n\n每块2次LN、2条残差、1个GDFN\n内部算子见独立展开页\n\n并未叠加“全Decoder TKSA”实验\n无新增整套RGB编码器\n无专家、CLIP或任务标签输入',7.5)
    d.text(118,143,'频率模块完整展开页：\n'+arm+'_fre1_detail\n'+arm+'_fre2_detail\n'+arm+'_fre3_detail\n\n每模块保留原FreRefine\n最终 channel_cross_agg 被替换\nalpha=1时不执行旧聚合\n\n网络内部不Clamp输出\n测试阶段再Clamp到[0,1]\nH、W须兼容三次2倍下采样',7.5)
    d.save(arm+'_u_full')


def frequency(arm,scale,c,divisor):
    joint=arm=='joint';title='联合Q/K' if joint else '双分支'
    d=Draw(130,328 if joint else 365,f'{scale} 完整展开：{title}',
           f'C={c}；4头；空间大小 h=H/{divisor}, w=W/{divisor}；各尺度参数独立',figwidth=17)
    x=d.box(3,2,43,8,'原始退化RGB图像 X',BLUE,10)
    s=d.box(84,2,42,8,f'当前恢复特征 S：B×{c}×h×w',GREEN,9)
    resize=d.box(3,15,43,8,'双线性Resize到h×w\nalign_corners=False',BLUE,8)
    embed=d.box(3,29,43,8,f'legacy.conv1：Conv3×3，3→{c}',GREEN,8)
    cutoff=d.box(3,45,54,24,f'截止范围预测\nGAP → Conv1×1 {c}→{max(c//8,8)} → GELU\n→ Conv1×1 → 2\ncutoff = 0.06 + 0.12 × sigmoid(logits)',PURPLE,8)
    fft=d.box(67,45,54,16,'FP32 FFT2，norm="forward"\nRoll移频至中心 → 复数频谱 Z',PURPLE,9)
    mask=d.box(3,76,54,23,'归一化频率网格 fy、fx\nr=sqrt((fy/cy)²+(fx/cx)²+1e-12)\n低频掩码 ML=sigmoid((1-r)/0.12)\n高频掩码 MH=1-ML',PURPLE,8)
    low=d.box(3,108,54,16,'Z×ML → 逆Roll → IFFT2\n取绝对值 abs → 转回嵌入特征dtype\n低频引导输入',PURPLE,8)
    high=d.box(67,108,54,16,'Z×MH → 逆Roll → IFFT2\n取绝对值 abs → 转回嵌入特征dtype\n高频引导输入',PURPLE,8)
    ca_l=d.box(3,134,54,16,'channel_cross_h：通道交叉注意力\nQ来自低频引导；K、V来自S\n输出低频引导恢复特征 L',GREEN,8)
    ca_h=d.box(67,134,54,16,'channel_cross_l：通道交叉注意力\nQ来自高频引导；K、V来自S\n输出高频引导恢复特征 H',GREEN,8)
    cg=d.box(3,160,54,20,f'ChannelGate(L)\nGAP与GMP → 共享MLP\n1×1 {c}→{c//16} → ReLU → 1×1 →{c}\n两路相加 → Sigmoid → 通道权重 a',GREEN,8)
    sg=d.box(67,160,54,20,'SpatialGate(H)\n沿通道取Mean与Max → 拼接2通道\nConv7×7：2→1 → Sigmoid\n得到空间权重 b',GREEN,8)
    gated=d.box(32,190,60,12,'原 FreRefine：L×b + H×a\n→ legacy.frequency_refine.proj，Conv1×1\n得到频带分支恢复特征 F',GREEN,8)
    for a,b in [(x,resize),(resize,embed),(embed,cutoff),(cutoff,mask),(low,ca_l),(high,ca_h),(ca_l,cg),(ca_h,sg)]:d.line([a['bottom'],b['top']])
    d.line([embed['right'],(62,33),fft['top']]);d.line([fft['bottom'],(95,102),low['top']])
    d.line([fft['bottom'],high['top']]);d.line([mask['bottom'],low['top']]);d.line([mask['right'],(124,87),(124,116),high['right']])
    d.line([s['bottom'],(128,12),(128,142),ca_h['right']],color='#397d52')
    d.line([(128,130),(62,130),(62,142),ca_l['right']],color='#397d52')
    d.line([cg['bottom'],gated['top']],label='调制H')
    d.line([sg['bottom'],gated['top']],label='调制L')
    d.line([ca_l['left'],(1,142),(1,196),gated['left']],color='#397d52')
    d.line([ca_h['right'],(125,142),(125,196),gated['right']],color='#397d52')
    if joint:
        cond=d.box(3,213,68,18,f'Concat(S,L,H)：{3*c}通道\nConv1×1 {3*c}→{c} → GELU\nDWConv3×3 → GELU → 每token LayerNorm',PURPLE,8)
        pa=d.box(76,213,47,18,'PairAttention\nQsrc=条件特征；Ksrc=条件特征\nVsrc=F\n局部/全局聚合及校准见展开页',PURPLE,8)
        d.line([gated['bottom'],(99,207),pa['top']],label='F只作V来源')
        d.line([ca_l['left'],(0,142),(0,219),cond['left']],color='#8961a7')
        d.line([ca_h['right'],(127,142),(127,207),cond['top']],color='#8961a7')
        d.line([(128,15),(129,210),cond['top']],color='#397d52',label='S')
        d.line([cond['right'],pa['left']],label='共同生成Q/K')
        new=pa;legacy_y=246;mix_y=269;out_y=296
    else:
        sp=d.box(3,214,57,18,f'空间路径\nConv1×1 {c}→{c} → GELU → DW3×3\n→ GELU → Conv1×1 → 加S\n得到 S0',PURPLE,8)
        fp=d.box(76,214,47,18,'频带路径 F0=F\n上述FreRefine即频带处理算子\n不新增整套编码器',GREEN,8)
        d.line([gated['bottom'],fp['top']]);d.line([(128,15),(129,207),sp['top']],color='#397d52',label='S')
        sf=d.box(3,244,57,17,'PairAttention：F→S\nQsrc=S0；Ksrc=F0；Vsrc=F0\n局部/全局关系＋校准',PURPLE,8)
        fs=d.box(76,244,47,17,'PairAttention：S→F\nQsrc=F0；Ksrc=S0；Vsrc=S0\n局部/全局关系＋校准',PURPLE,8)
        d.line([sp['bottom'],sf['top']],label='Q')
        d.line([fp['bottom'],fs['top']],label='Q')
        d.line([fp['left'],(68,223),(68,240),sf['right']],label='K/V')
        d.line([sp['right'],(64,223),(64,265),(126,265),(126,252),fs['right']],label='K/V')
        su=d.box(3,274,57,9,'S1 = S0 + Attention(F→S)',PURPLE,8)
        fu=d.box(76,274,47,9,'F1 = F0 + Attention(S→F)',PURPLE,8)
        d.line([sf['bottom'],su['top']]);d.line([fs['bottom'],fu['top']])
        new=d.box(32,292,60,10,f'Concat(S1,F1) → Conv1×1：{2*c}→{c}\n新融合响应 New',PURPLE,8)
        d.line([su['bottom'],new['top']]);d.line([fu['bottom'],new['top']])
        legacy_y=312;mix_y=333;out_y=350
    legacy=d.box(3,legacy_y,57,14,'旧 channel_cross_agg（冻结）\nQ来自S；K/V来自F\n仅在alpha<1或诊断模式执行',GRAY,8,dash=True)
    d.line([gated['left'],(0,196),(0,legacy_y+7),legacy['left']],dash=True)
    d.line([(128,15),(129,legacy_y+7),legacy['right']],dash=True)
    mix=d.box(40,mix_y,69,13,'有限迁移：A=(1-alpha)×Old + alpha×New\nalpha由成功Adam更新数决定；1536次到1\nalpha=1：仅执行New，不执行旧聚合',ORANGE,8)
    d.line([legacy['bottom'],mix['left']],dash=True);d.line([new['bottom'],mix['top']],color='#8961a7')
    out=d.box(34,out_y,83,12,f'输出 O = A×para1 + S×para2\npara1、para2为各通道独立的可学习系数：{c}×1×1',ORANGE,8)
    d.line([mix['bottom'],out['top']]);d.line([(128,15),(129,out_y+6),out['right']],color='#397d52')
    d.text(2,(321 if joint else 364),'L/H为频带引导恢复特征，并非保证频谱纯低通/高通；_modulate在本实验为恒等映射。',7)
    d.save(f'{arm}_{scale}_detail')


def transformer_details():
    d=Draw(120,127,'TransformerBlock 完整算子与两条残差','适用于U型图的所有44个块；TKSA块只替换Attention内部，不替换GDFN')
    x=d.box(3,4,20,8,'块输入 X',GREEN,9)
    n1=d.box(28,4,22,8,'LN1：逐像素通道归一化',GREEN,8)
    a=d.box(55,4,24,8,'MDTA 或 TKSA',ORANGE,9)
    r1=d.box(85,4,30,8,'X1=X+Attention(LN1(X))',GREEN,8)
    n2=d.box(4,24,25,8,'LN2(X1)',GREEN,9)
    f=d.box(40,24,30,8,'GDFN',GREEN,9)
    r2=d.box(80,24,35,8,'输出=X1+GDFN(LN2(X1))',GREEN,8)
    for aa,bb in [(x,n1),(n1,a),(a,r1)]:d.line([aa['right'],bb['left']])
    d.line([x['top'],(13,-1),(100,-1),r1['top']]);d.line([r1['bottom'],(100,18),(16,18),n2['top']])
    d.line([n2['right'],f['left']]);d.line([f['right'],r2['left']])
    d.line([r1['right'],(118,8),(118,28),r2['right']])
    d.box(3,42,54,27,'WithBias LayerNorm\nB×C×h×w → B×(hw)×C\n逐token求通道均值mu及方差var\n(X-mu)/sqrt(var+1e-5) × weight + bias\n重排回B×C×h×w',BLUE,9)
    d.box(64,42,53,27,'GDFN 完整流程\nConv1×1：C→2m，m=int(2.66C)\nDWConv3×3：2m通道 → 切成A、B\nGELU(A) × B\nConv1×1：m→C',GREEN,9)
    d.box(3,79,114,25,'MDTA 完整流程\nConv1×1：C→3C → DWConv3×3 → 拆Q/K/V → 分头[B,heads,d,hw]\nQ、K沿空间维hw归一化 → logits=temperature×QK^T，关系为d×d\nSoftmax沿键通道 → Attention×V → 合并头恢复H×W → Conv1×1：C→C\n注意：这是通道注意力，和新增PairAttention的空间关系不同。',GREEN,9)
    d.text(4,113,'每阶段GDFN隐藏通道m：C48→127；C96→255；C192→510；C384→1021。\n所有普通主干卷积bias=False；FreRefine输出投影、软截止头等按各自模块定义保留bias。',8)
    d.save('transformer_mdta_gdfn_detail')


def tksa_details():
    d=Draw(115,115,'已训练 TKSA 完整展开','当前两条空频路线仅 decoder_level1.2 使用TKSA：C=96，heads=1；其他43块为MDTA')
    a=d.box(20,2,75,11,'LN1后的输入 → Conv1×1 96→288 → DWConv3×3\n拆分Q/K/V，分头；Q、K沿空间维归一化',ORANGE,9)
    logits=d.box(25,22,65,10,'通道关系 logits=temperature×QK^T\n[B,1,96,96]',ORANGE,9);d.line([a['bottom'],logits['top']])
    masks=[]
    for i,(ratio,k) in enumerate([('1/2',48),('2/3',64),('3/4',72),('4/5',76)]):
        masks.append(d.box(1+i*28.5,43,27,18,f'比例 {ratio}\n每行Top-{k}\n丢弃位置=-inf\nSoftmax归一化',ORANGE,8))
        d.line([logits['bottom'],masks[-1]['top']])
    mix=d.box(24,72,67,12,'4个可学习 mixture_logits → Softmax\n四种关系矩阵加权求和得到A\n混合权重跨输入共享，不是任务动态生成',ORANGE,8)
    for m in masks:d.line([m['bottom'],mix['top']])
    out=d.box(24,94,67,13,'A×V → 合并头 → Conv1×1 96→96\n接回Transformer第1条残差；随后LN2和GDFN\n本TKSA始终保持 sparse_progress=1',GREEN,8)
    d.line([mix['bottom'],out['top']]);d.save('tksa_detail')


def pair_details():
    d=Draw(130,183,'PairAttention 空间局部／全局聚合完整展开','联合Q/K路线每尺度1个实例；双分支每尺度2个独立参数实例；每个实例4头')
    q=d.box(2,2,37,10,'Query来源 Qsrc\n联合路线为条件特征；双路为S0/F0',PURPLE,8)
    k=d.box(46,2,37,10,'Reference来源 Ksrc',PURPLE,9)
    v=d.box(90,2,37,10,'Value来源 Vsrc',GREEN,9)
    qn=d.box(2,22,37,17,'Linear Wq：C→C\n分头[B,heads,N,d]\n沿d归一化 → 基础q\nN=h×w，d=C/heads',PURPLE,8)
    loc=d.box(46,22,37,17,'K：共享Wkv的前C通道\n沿d归一化\nUnfold3×3 → 9个局部K',PURPLE,8)
    vl=d.box(90,22,37,17,'V：共享Wkv的后C通道\nUnfold3×3 → 9个局部V\nV不按d归一化',GREEN,8)
    for aa,bb in [(q,qn),(k,loc),(v,vl)]:d.line([aa['bottom'],bb['top']])
    qp=d.box(2,49,37,21,'q + 可学习query_embedding\n× softplus(temperature)\n× log(有效局部数+G)\n得到用于匹配的q_scaled',PURPLE,8)
    poolk=d.box(46,49,37,21,'Ksrc：Conv1×1 SR → GELU\n→ AdaptiveAvgPool(ph,pw)\n→ token LayerNorm → Wk\n沿d归一化 → 全局K',PURPLE,8)
    poolv=d.box(90,49,37,21,'Vsrc：相同SR/GELU/Pool\n→ 相同LayerNorm → Wv\n得到G个全局V\nSR、Norm参数与K路径共享',GREEN,8)
    d.line([qn['bottom'],qp['top']]);d.line([k['right'],(86,7),(86,47),poolk['top']]);d.line([v['right'],(129,7),(129,47),poolv['top']])
    ll=d.box(2,81,53,17,'局部logits：q_scaled·Klocal\n+ 可学习的9位置相对偏置\n边界无效位置mask为-inf',PURPLE,8)
    gl=d.box(73,81,54,17,'全局logits：q_scaled·Kglobal\n+ 连续位置偏置CPB\nG=ph×pw ≤49',PURPLE,8)
    d.line([qp['bottom'],ll['top']]);d.line([loc['bottom'],ll['right']])
    d.line([qp['right'],(43,76),gl['top']]);d.line([poolk['bottom'],gl['top']])
    soft=d.box(29,108,72,13,'Concat(局部9个logits，全局G个logits)\n共享一次Softmax，再拆为Plocal、Pglobal',PURPLE,9)
    d.line([ll['bottom'],soft['top']]);d.line([gl['bottom'],soft['top']])
    cal=d.box(12,131,107,22,'查询记忆校准：使用未加embedding/temperature的基础q\ngL=1+tanh(alphaL)×tanh(q·ML+bL)，gG同理\nML形状[heads,d,9]；MG为[heads,d,7,7]，按池化网格插值\nP乘对应g，再除以两支总权重之和+1e-6',PURPLE,8)
    d.line([soft['bottom'],cal['top']]);d.line([qn['left'],(0,30),(0,142),cal['left']],label='基础q检索记忆')
    out=d.box(26,164,78,13,'Plocal×Vlocal + Pglobal×Vglobal\n合并头并恢复H×W → Linear输出投影 C→C',PURPLE,9)
    d.line([cal['bottom'],out['top']]);d.line([vl['right'],(129,31),(129,170),out['right']],color='#397d52')
    d.line([poolv['left'],(88,60),(88,158),out['top']],color='#397d52')
    d.text(2,181,'ph=min(7,max(1,h//2))，pw同理；CPB：归一化相对坐标→符号log变换→Linear2→512→ReLU→Linear→heads。',7)
    d.save('pair_attention_detail')


def ca_details():
    d=Draw(115,99,'保留的通道交叉注意力 CA 完整展开','用于每个频率模块的高频／低频引导；旧最终聚合CA仅作为迁移或干预参考')
    q=d.box(2,3,48,12,'查询输入 Xq\nConv1×1 C→C → DWConv3×3',GREEN,9)
    kv=d.box(65,3,48,12,'键值输入 Xkv\nConv1×1 C→2C → DWConv3×3',GREEN,9)
    qr=d.box(2,26,48,13,'Q：分头[B,heads,d,N]\n沿空间N归一化',GREEN,9)
    kr=d.box(65,26,48,13,'拆分K/V → 分头[B,heads,d,N]\n仅K沿空间N归一化',GREEN,9)
    d.line([q['bottom'],qr['top']]);d.line([kv['bottom'],kr['top']])
    a=d.box(25,51,65,12,'A=Softmax(temperature×QK^T)\n关系矩阵[B,heads,d,d]',GREEN,9)
    d.line([qr['bottom'],a['top']]);d.line([kr['bottom'],a['top']])
    out=d.box(25,73,65,12,'A×V → 合并头 → Conv1×1 C→C\n输出本身无额外残差，加法在外层',GREEN,9)
    d.line([a['bottom'],out['top']]);d.line([kr['right'],(114,33),(114,79),out['right']])
    d.text(2,91,'channel_cross_h：Q=低频引导，K/V=S；channel_cross_l：Q=高频引导，K/V=S。\n旧 channel_cross_agg：Q=S，K/V=FreRefine输出F。名称中的h/l并不等于其实际Q输入频带。',8)
    d.save('channel_cross_attention_detail')


def notes():
    d=Draw(115,105,'训练迁移、保留模块与结构核对','这些说明区分实际执行路径、checkpoint兼容字段与训练设置')
    d.box(2,2,111,29,'训练与推理接口\n网络只接收退化RGB图像；没有干净图、任务标签、专家或CLIP作为推理输入。\n训练为五任务各20%：denoise sigma25、derain、dehaze、deblur、enhance。\nDecoder、Latent、down3_4和频率模块解冻；其余Encoder和较早下采样冻结。\n40轮恒定学习率；每5轮报告；不自动停训或降学习率。',GREEN,10)
    d.box(2,38,111,25,'迁移执行路径\nalpha=0：直接执行完整旧FreModule，与最优载体输出一致。\n0<alpha<1：计算新融合与冻结旧聚合的加权结果。1536次成功更新后alpha=1。\nalpha=1：跳过旧 channel_cross_agg，仍保留/训练FFT、软截止头、频带CA与FreRefine。\n新输出头零初始化；初始化无损仅指alpha0，不能推断纯替换性能无损。',ORANGE,10)
    d.box(2,70,111,23,'checkpoint中保留、当前前向不执行的兼容模块\n每尺度 legacy.conv（旧3×3输入卷积，实际使用conv1）、score_gen（旧7×7）、rate_conv（旧截止预测）。\nconditioning="mask"，无task_feature/task_classifier/局部任务调制；_modulate为恒等。\narm/version/progress等buffer用于校验或调度，不是恢复分支。\n激活检查点只影响重计算/显存，不是新增网络层。',GRAY,9)
    d.save('migration_and_inactive_modules')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for arm in ('joint','dual'):overview(arm)
    for arm in ('joint','dual'):
        for scale,c,divisor in [('fre1',384,8),('fre2',192,4),('fre3',96,2)]:frequency(arm,scale,c,divisor)
    transformer_details();tksa_details();pair_details();ca_details();notes()
    for arm in ('joint','dual'):
        records=[r for r in manifest['stages'] if r['diagram_arm']==arm]
        assert len(records)==44 and sum(r['attention']=='TKSA' for r in records)==1
    with PdfPages(OUT/'complete_architecture_booklet.pdf') as pdf:
        for _,fig in pages:pdf.savefig(fig,bbox_inches='tight')
    (OUT/'architecture_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    lines=['# 完整U型网络结构图册','',
        '按当前joint/dual代码绘制；每张U型总图逐块列出44个Transformer。三尺度频率模块分别完整展开。',
        '总图与算子展开页共同构成完整结构；不将模块定义的重复调用误画成共享参数。','',
        '[下载13页完整PDF](complete_architecture_booklet.pdf)','',
        '两条路线保留软频带＋单处TKSA；全Decoder尺度TKSA属于另一独立实验，不在此图中。','']
    for name,_ in pages:
        lines.extend([f'## {name}','',f'[可缩放SVG]({name}.svg) ｜ [PNG]({name}.png)','',f'![]({name}.png)',''])
    (OUT/'README.md').write_text('\n'.join(lines))
    print(json.dumps(dict(pages=len(pages),output=str(OUT),blocks_per_arm=44,frequency_scales=3),ensure_ascii=False))
    plt.close('all')


if __name__=='__main__':main()
