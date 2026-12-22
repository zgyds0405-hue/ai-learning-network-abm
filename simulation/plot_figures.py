"""Draw the paper's Figures 2 and 3 at their final 160 mm width from check_results.py output."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import sys
root=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'check'
D=np.load(root/'check/traces.npz')
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial Unicode MS','Noto Sans CJK SC','SimHei','DejaVu Sans'],'pdf.fonttype':42,
'font.size':9,'axes.titlesize':9.6,'xtick.labelsize':8.4,'ytick.labelsize':8.4,'axes.labelsize':9,'axes.linewidth':.65,
'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#456073','axes.labelcolor':'#172F42',
'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.width':.55,'ytick.major.width':.55,
'xtick.color':'#243B49','ytick.color':'#243B49','xtick.major.pad':1.7,'ytick.major.pad':1.7,
'grid.color':'#D2DDE1','grid.linestyle':':','grid.linewidth':.6,'axes.axisbelow':True,'axes.unicode_minus':False,'path.simplify':False})
W=160/25.4
colors=['#667580','#C96A0B','#1765A0','#008566']
styles=[(0,(4,2)),(0,(5,1.5,1,1.5)),'-',(0,(2.4,2.2))]
seq=['#626F7C','#D17B00','#48A5CB','#00856D','#1269AC','#253753']
sls=[(0,(4,2)),(0,(5,1.5,1,1.5)),(0,(2,1.4)),'-',(0,(6,1.4)),'-']
def axesgrid(height,nrow,top,gap,bottom):
    fig=plt.figure(figsize=(W,height/72))
    ax=[]
    ph=(height-top-bottom-(nrow-1)*gap)/nrow
    for r in range(nrow):
        for x in (43.5,274):
            ax.append(fig.add_axes([x/(W*72),1-(top+r*(ph+gap)+ph)/height,168/(W*72),ph/height]))
    return fig,ax
def prepare(ax,title,yl,yt,fmt='%.2f',start=0,hist=False):
    ax.set_title(title,loc='left',pad=4,color='#102C3D')
    ax.set_xlabel('学习轮次 $n$' if not hist else 'AI 时间占比 $u_i$',labelpad=.2)
    ax.set_ylabel(yl,labelpad=1)
    ax.set_yticks(yt);ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
    if hist:
        ax.set_xticks(np.linspace(0,1,6)); ax.set_xlim(0,1)
    else:
        ax.set_xticks([start,50,100,150,200]);ax.set_xlim(start,200)
    ax.grid(True)
def traces(ax,arr,idx=None,start=0,bands=True,cs=colors,ls=styles):
    for j in (range(len(arr)) if idx is None else idx):
        a=arr[j,:,start:];x=np.arange(start,201)
        y=a.mean(axis=0);s=a.std(axis=0)
        if bands:ax.fill_between(x,y-s,y+s,color=cs[j],alpha=.13,lw=0)
        ax.plot(x,y,color=cs[j],ls=ls[j],lw=(1.25 if j!=3 else 1.15),solid_capstyle='round')
def key(fig,cols,sty,labels,size):
    handles=[Line2D([],[],color=c,ls=s,lw=1.75) for c,s in zip(cols,sty)]
    fig.legend(handles,labels,loc='upper center',ncol=len(labels),bbox_to_anchor=(.5,1),frameon=False,
        borderaxespad=.05,borderpad=.1,handletextpad=.4,handlelength=2.0,columnspacing=1.3,fontsize=size)
def export(fig,name):
    fig.savefig(out/(name+'.pdf'))
    fig.savefig(root/'check'/(name+'.png'),dpi=180)
    plt.close(fig)
f,ax=axesgrid(389,3,37,48,28)
key(f,colors,styles,['S1  固定比例','S2  自主试错','S3  同伴参考','S4  参考与技巧支持'],9.5)
for i,(name,title,yl,yt,fmt) in enumerate([
    ('u_mean','(a)  平均 AI 时间占比','占比',[.50,.53,.56,.59],'%.2f'),
    ('u_var','(b)  学生间的占比方差','方差',[.04,.05,.06,.07,.08],'%.2f'),
    ('u_final','(c)  第 200 轮的占比分布','概率密度',[0,1,2,3,4],'%d'),
    ('h1_mean','(d)  平均独立能力','能力值',[.2,.4,.6,.8],'%.1f'),
    ('h2_mean','(e)  平均 AI 协作能力','能力值',[.2,.4,.6,.8],'%.1f'),
    ('P_mean','(f)  S3、S4 相对 S2 的均分差','分差（分）',[0,.1,.2,.3,.4],'%.1f')]):
    a=D['f2_'+name]; aa=ax[i]
    if i==2:
        bins=np.linspace(0,1,25)
        for j in range(4):
            vals,_=np.histogram(a[j].ravel(),bins=bins,density=True)
            aa.stairs(vals,bins,lw=0,color=colors[j],fill=True,alpha=.105)
            aa.stairs(vals,bins,lw=1.05,ls=styles[j],color=colors[j])
    elif i==5:
        traces(aa,a-a[1:2],idx=[2,3])
        aa.axhline(0,color='#566879',lw=.55)
    else:
        traces(aa,a)
    prepare(aa,title,yl,yt,fmt,hist=i==2)
    if i==3:
        inset=aa.inset_axes([.32,.21,.65,.50])
        traces(inset,a,start=40,bands=False)
        inset.set_xticks([40,120,200]);inset.set_xlim(40,200);inset.set_yticks([.943,.945,.947])
        inset.tick_params(labelsize=7.6,pad=1,length=1.9)
        inset.grid(True);inset.set_ylim(.9427,.94745)
        for sp in inset.spines.values():sp.set_visible(True);sp.set_linewidth(.45)
export(f,'fig1_network_vs_nonetwork')
f,ax=axesgrid(338,2,41,56,30)
key(f,seq,sls,[r'$\lambda$ = '+str(round(k*.2,1)) for k in range(6)],9.2)
for i,(name,title,yl,yt,fmt) in enumerate([
    ('u_mean','(a)  平均 AI 时间占比','占比',[.50,.52,.54,.56,.58,.60],'%.2f'),
    ('u_var','(b)  学生间的占比方差','方差',[.04,.05,.06,.07,.08],'%.2f'),
    ('h1_mean','(c)  平均独立能力','能力值',[.940,.942,.944,.946],'%.3f'),
    ('h2_mean','(d)  平均 AI 协作能力','能力值',[.80,.82,.84,.86,.88,.90],'%.2f')]):
    start=20 if i>=2 else 0
    traces(ax[i],D['f3_'+name],start=start,bands=i<2,cs=seq,ls=sls)
    prepare(ax[i],title,yl,yt,fmt,start=start)
export(f,'fig2_lambda_evolution')
