from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT
for extension in ("png", "pdf"):
    (OUTPUT / extension).mkdir(parents=True, exist_ok=True)
JP_FONT = "/usr/share/fonts/truetype/takao-gothic/TakaoGothic.ttf"
if Path(JP_FONT).exists(): font_manager.fontManager.addfont(JP_FONT)
plt.rcParams.update({
    "font.family": ["TakaoGothic", "Noto Sans CJK JP", "DejaVu Sans"],
    "font.size": 14,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "pdf.use14corefonts": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "savefig.facecolor": "white",
})

BLUE = "#174c78"
ORANGE = "#a54b19"
MARK = "#777777"
PLOT_RECT = (0.14, 0.22, 0.72, 0.68)
TICK_FONT = font_manager.FontProperties(family="DejaVu Sans Mono", size=13)


def y_tick_label(value, _position):
    value = 0.0 if abs(value) < .005 else value
    return f"{value:6.2f}"


def align_axes_labels(axis, *, right=False):
    figure_space = axis.figure.transFigure
    axis.yaxis.set_label_coords(.975 if right else .025, .5, transform=figure_space)
    axis.yaxis.label.set_verticalalignment("center")
    axis.yaxis.set_major_formatter(FuncFormatter(y_tick_label))
    axis.tick_params(axis="y", pad=4)
    for tick in axis.get_yticklabels():
        tick.set_fontproperties(TICK_FONT)


from matplotlib.ticker import MaxNLocator
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams['path.simplify']=True; plt.rcParams['path.simplify_threshold']=.015
styles=[(BLUE,'-',1.35),(ORANGE,(0,(5,2.5)),1.35),('#19765d',(0,(3,2,1,2)),1.18),('#75468a',(0,(1,3)),1.15)]
fields=['voltage','current','phase','angular_velocity']
labels=[r'端子電圧 $V$ [p.u.]',r'系統側電流 $I$ [p.u.]',r'内部位相角 $\delta$ [rad]',r'角速度 $\omega$ [rad/s]']
cases=['stable','acceleration','deceleration','both']
titles=['脱調なし','加速脱調','減速脱調','加速・減速脱調','加速・減速脱調（事故時拡大）']
def draw(fig,rect,z,j,zoom,case):
 ax=fig.add_axes(rect)
 ax.set(xlim=(.95,1.30) if zoom else (0,10),xlabel=r'時刻 $t$ [s]')
 ax.xaxis.set_major_locator(MultipleLocator(.05 if zoom else 1))
 ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.2f}' if zoom else f'{v:.0f}'))
 ax.tick_params(axis='x',pad=4)
 for tick in ax.get_xticklabels(): tick.set_fontproperties(TICK_FONT)
 ax.grid(alpha=.38,color='#bcc6ce',linewidth=.55)
 ax.set_axisbelow(True)
 for v in [1,1.2]:ax.axvline(v,color=MARK,lw=.85,ls=(0,(3,2)),zorder=2)
 ax.set_ylabel(labels[j])
 vals=z[:,1+4*j:5+4*j]
 for i,(color,ls,lw) in enumerate(styles):
  ax.plot(z[:,0],vals[:,i],lw=lw,ls=ls,color=color,label='GFM '+str([1,2,3,7][i]))
 ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
 ax.margins(y=.08)
 if j==0:ax.set_ylim(.05,1.65)
 if j==1:ax.set_ylim(-.08,2.25)
 if j==2 and not zoom:
  if case==1:
   ax.set_ylim(-5,50)
   ax.yaxis.set_major_locator(MultipleLocator(10))
  for i,sign in [(0,1),(1,-1)]:
   ind=np.flatnonzero(sign*(vals[:,i]-vals[0,i])>=2*np.pi)
   if len(ind):
    k=ind[0];ax.plot(z[k,0],vals[k,i],'o',ms=4,color=styles[i][0],zorder=6)
 align_axes_labels(ax)
 return ax
with PdfPages(ROOT/'8bus_time_simulation.pdf') as pages:
 for k,name in enumerate(cases+['both']):
  a=np.loadtxt(ROOT/'data'/(name+'.csv'),delimiter=',',skiprows=1)
  assert np.isfinite(a).all() and a[-1,0]==20 and np.all(np.diff(a[:,0])>=0)
  zoom=k==4
  z=a[(a[:,0]>=.95)&(a[:,0]<=1.3)] if zoom else a[a[:,0]<=10]
  overview=plt.figure(figsize=(8.4,11.7))
  overview.text(.14,.95,titles[k],fontsize=18,color=BLUE)
  p,g=[(.5,2.59),(.8,2.59),(.5,2.6),(.8,2.6),(.8,2.6)][k]
  overview.text(.14,.917,rf'$P_{{set,1}}={p:.2f}$ p.u.     $G_{{load}}={g:.3f}$ p.u.      $G_{{fault}}=20$ p.u.',size=12)
  for j in range(4):
   f=plt.figure(figsize=(8.4,2.4))
   ax=draw(f,PLOT_RECT,z,j,zoom,k)
   ax.xaxis.set_label_coords(.5,.104,transform=f.transFigure)
   f.legend(*ax.get_legend_handles_labels(),ncols=4,loc='center right',bbox_to_anchor=(.86,.951),frameon=False,borderaxespad=0,borderpad=.05,fontsize=12,columnspacing=1.2)
   stem=f'{k+1:02d}_{name}'+('_zoom' if zoom else '')+f'_{j+1:02d}_{fields[j]}'
   f.savefig(ROOT/'png'/(stem+'.png'),dpi=300)
   f.savefig(ROOT/'pdf'/(stem+'.pdf'))
   plt.close(f)
   ax2=draw(overview,[.14,.704-.204*j,.72,.15],z,j,zoom,k)
   ax2.yaxis.set_label_coords(.025,.5*(.15)+.704-.204*j,transform=overview.transFigure)
   if j<3:ax2.set_xlabel('')
  overview.legend(*ax2.get_legend_handles_labels(),ncols=4,loc='center right',bbox_to_anchor=(.86,.88),frameon=False,borderaxespad=0,borderpad=.05,fontsize=12,columnspacing=1.2)
  overview.text(.10,.020,'縦破線は事故発生（1.0 s）と除去（1.2 s）。位相角の丸印は各方向で最初の1回転。',size=10)
  pages.savefig(overview);plt.close(overview)
