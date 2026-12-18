"""Render thesis figures from saved numeric data. Use --run for TD3 and --mc for Monte Carlo."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.collections import QuadMesh
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FormatStrFormatter
import numpy as np


import plot_config as style

PACKAGE = Path(__file__).resolve().parents[1]
CMAP = plt.get_cmap(style.COLORMAP).with_extremes(bad=style.MISSING_COLOR)
NORM = Normalize(*style.PROBABILITY_LIMITS, clip=True)
INDEX = []
FORMATS = ("png", "pdf")


def figure(size):
    fig = plt.figure(figsize=(size[0] / 25.4, size[1] / 25.4), facecolor="white")
    return fig


def axes(fig, dimensions):
    width, height = fig.get_size_inches() * 25.4
    x, y, w, h = dimensions
    return fig.add_axes([x / width, y / height, w / width, h / height])


def save(fig, target, group, method, episodes, hazards, kind, bar, caption):
    target.parent.mkdir(parents=True, exist_ok=True)
    write_images(fig, target)
    plt.close(fig)
    name = target.name
    relative = target.relative_to(group)
    INDEX.append((relative.as_posix(), method, episodes, hazards, kind, bar, caption,
                  "fig:8bus-" + name.replace("_", "-")))


def write_images(fig, target):
    for ext in FORMATS:
        meshes = []
        if ext == "pdf":
            meshes = [item for item in fig.findobj(QuadMesh) if item.get_label() == "safety_cells"]
            # A thin same-color stroke prevents hairlines in vector PDF viewers.
            for mesh in meshes:
                mesh.set_edgecolor("face")
                mesh.set_linewidth(style.PDF_CELL_EDGE_WIDTH)
        output = target.with_suffix("." + ext)
        temporary = output.with_suffix("." + ext + ".tmp")
        fig.savefig(temporary, format=ext, dpi=style.DPI, facecolor="white")
        temporary.replace(output)
        for mesh in meshes:
            mesh.set_edgecolor("none")
            mesh.set_linewidth(0)


def add_colorbar(fig, region, font=style.FONT_SIZE):
    cax = axes(fig, region)
    colorbar = fig.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax,
                            ticks=[0, .2, .4, .6, .8, 1])
    colorbar.set_label(style.P_LABEL, fontsize=font, labelpad=2)
    cax.tick_params(labelsize=font, pad=1.5)
    colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))


def grid_edges(values):
    return np.r_[values[0], (values[1:] + values[:-1]) / 2, values[-1]]


def panel(ax, grid, values, *, xlabel=False, ylabel=False, xticks=True, yticks=True,
          font=style.FONT_SIZE):
    ax.pcolormesh(*grid, np.ma.masked_invalid(values.T), shading="flat", cmap=CMAP, norm=NORM, label="safety_cells")
    ax.set(xlim=(.5, 1), ylim=(2.58, 2.605), xticks=style.X_TICKS, yticks=style.Y_TICKS)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.tick_params(labelsize=font, labelbottom=xticks, labelleft=yticks, pad=2)
    if xlabel:
        ax.set_xlabel(style.X_LABEL, fontsize=font, labelpad=3)
    if ylabel:
        ax.set_ylabel(style.Y_LABEL, fontsize=font, labelpad=3)


def individual(root, directory, stem, grid, q, method, episode):
    for i, suffix in enumerate(style.SUFFIXES):
        for bar in (True, False):
            fig = figure(style.INDIVIDUAL_SIZE)
            panel(axes(fig, style.INDIVIDUAL_AXES), grid, q[i], xlabel=True, ylabel=True)
            if bar:
                add_colorbar(fig, style.INDIVIDUAL_COLORBAR)
            target = directory / "individual" / f"{stem}_{suffix}{'' if bar else '_no_colorbar'}"
            details = f"{method}の{style.HAZARDS[i]}に関する安全確率"
            if episode:
                details = f"{method}の{episode}時点における{style.HAZARDS[i]}の安全確率"
            save(fig, target, root, method, episode or "—", style.HAZARDS[i], "独立", "あり" if bar else "なし",
                 details + "（20秒）。")


def pair(root, directory, stem, grid, q, method, episode):
    for labelled in (True, False):
        fig = figure(style.PAIR_SIZE)
        for i, rect in enumerate(style.PAIR_AXES):
            ax = axes(fig, rect)
            panel(ax, grid, q[i], xlabel=True, ylabel=True)
            if labelled:
                ax.set_title(style.HAZARDS[i], fontsize=style.FONT_SIZE, pad=3)
        add_colorbar(fig, style.PAIR_COLORBAR)
        name = stem if labelled else stem + "_unlabeled"
        caption = f"{method}の加速脱調と減速脱調に関する安全確率"
        if episode:
            caption = f"{method}の{episode}時点における加速脱調と減速脱調に関する安全確率"
        save(fig, directory / "combined" / name, root, method, episode or "—", "両方", "結合", "共通",
             caption + "（左は加速、右は減速、20秒）。")


def progress(root, directory, key, grid, probabilities):
    method = style.METHODS[key][0]
    episodes = tuple(probabilities)
    for compact in (False, True):
        for labelled in (True, False):
            fig = figure(style.A4_SIZE if compact else style.WIDE_SIZE)
            for i, episode in enumerate(episodes):
                block, column = divmod(i, 3) if compact else (0, i)
                for hazard in range(2):
                    if compact:
                        rect = (21 + 43 * column, 123 - 73 * block - 32 * hazard, 34, 27)
                    else:
                        rect = (20 + 29.2 * column, 43 - 32 * hazard, 23.2, 24)
                    ax = axes(fig, rect)
                    panel(ax, grid, probabilities[episode][hazard],
                          xticks=hazard == 1, yticks=column == 0,
                          font=style.SMALL_FONT if not compact else style.FONT_SIZE)
                    ax.set_xticks([.5,.75,1.],labels=['0.5','0.75','1.0'])
                    ax.set_yticks([2.580,2.590,2.600])
                    if not hazard and labelled:
                        ax.set_title(f"{episode // 10_000}万", fontsize=style.FONT_SIZE, pad=3)
                    if column == 0 and labelled:
                        width, height = style.A4_SIZE if compact else style.WIDE_SIZE
                        fig.text(7.45 / width, (rect[1] + rect[3] / 2) / height,
                                 ["加速", "減速"][hazard], fontsize=style.SMALL_FONT,
                                 rotation=90, ha="center", va="center")
            width = style.A4_SIZE[0] if compact else style.WIDE_SIZE[0]
            fig.text(3.8 / width, .51, style.Y_LABEL, rotation=90, ha="center", va="center",
                     fontsize=style.FONT_SIZE if compact else style.SMALL_FONT)
            if compact:
                add_colorbar(fig, (148, 17, 2.6, 133))
                fig.text(.5, .015, style.X_LABEL, ha="center", fontsize=style.FONT_SIZE)
            else:
                add_colorbar(fig, (166, 11, 2.6, 56), style.SMALL_FONT)
                fig.text(.49, .014, style.X_LABEL, ha="center", fontsize=style.SMALL_FONT)
            tail = ("_a4" if compact else "") + ("_unlabeled" if not labelled else "")
            save(fig, directory / "combined" / f"{key}_progress{tail}", root, method,
                 "・".join(f"{n // 10_000}万" for n in episodes), "両方", "結合", "共通",
                 f"{method}における安全確率分布の学習過程（各組の上段は加速、下段は減速、20秒）。")




if Path("/usr/share/fonts/truetype/takao-gothic/TakaoPGothic.ttf").exists():
    matplotlib.font_manager.fontManager.addfont("/usr/share/fonts/truetype/takao-gothic/TakaoPGothic.ttf")
else:
    style.FONT = "Noto Sans CJK JP"
plt.rcParams.update({"font.family":style.FONT,"font.size":style.FONT_SIZE,"mathtext.fontset":"cm","axes.linewidth":style.AXIS_WIDTH,"axes.unicode_minus":False,"xtick.major.size":style.TICK_LENGTH,"ytick.major.size":style.TICK_LENGTH,"xtick.major.width":style.TICK_WIDTH,"ytick.major.width":style.TICK_WIDTH,"pdf.fonttype":42,"ps.fonttype":42})
root=PACKAGE/"output"/"figures"
def prep(data):
    v=data[(data[:,1]>=2.58)&(data[:,1]<=2.605)]
    v=v[np.lexsort((v[:,0],v[:,1]))]
    x,y=np.unique(v[:,0]),np.unique(v[:,1])
    assert len(x)*len(y)==len(v) and np.isfinite(v).all()
    return (grid_edges(x),grid_edges(y)),v[:,2:].reshape(len(y),len(x),2).T

def render_mc():
    files = sorted((PACKAGE/'output/mc').glob('round_*.csv'))
    if not files:
        raise FileNotFoundError('Run monte_carlo.jl first')
    rows=[]
    for f in files:
        a=np.loadtxt(f,delimiter=',',skiprows=1)
        assert a.shape==(630,10) and not np.isnan(a).any()
        rows.append(a[np.lexsort((a[:,1],a[:,2]))])
    a=np.stack(rows)
    xy=a[0,:,1:3]
    assert (a[:,:,1:3]==xy).all() and np.unique(xy,axis=0).shape==(630,2)
    safe=np.isposinf(a[:,:,-2:])
    z=np.column_stack((safe.mean(0),safe.all(2).mean(0),(~safe).all(2).mean(0)))
    np.savetxt(PACKAGE/'output/mc/safety.csv',np.c_[xy,np.full(630,len(a)),z],
               header='P,G,n,no_acc,no_dec,neither,both_slips',comments='',delimiter=',',fmt='%.9g')
    grid,q=prep(np.c_[xy,z[:,:2]])
    for fn in (pair,individual):
        fn(root,root/'monte_carlo','monte_carlo_safety_probability',grid,q,'モンテカルロ法','')
    x,y=map(np.unique,xy.T)
    for idx,name in [(2,'neither'),(3,'both_slips')]:
        fig=figure(style.INDIVIDUAL_SIZE)
        panel(axes(fig,style.INDIVIDUAL_AXES),(grid_edges(x),grid_edges(y)),z[:,idx].reshape(len(y),len(x)).T,xlabel=True,ylabel=True)
        fig.axes[0].set_ylim(y[0],y[-1])
        fig.axes[0].set_yticks(style.Y_TICKS+[y[-1]])
        add_colorbar(fig,style.INDIVIDUAL_COLORBAR)
        if idx==3:
            fig.axes[1].set_ylabel('両方向の脱調発生確率')
        write_images(fig,root/'monte_carlo/individual'/name)
        plt.close(fig)
    print('MC trials per point:',len(a))


def render_td3(runs,episodes):
    import sys
    sys.path.insert(0,str(PACKAGE))
    import torch
    from agent.TD3_multiCritic32 import MultiCritic
    states=np.loadtxt(PACKAGE/'output/states.csv',delimiter=',')
    assert states.shape==(11211,27) and np.all(states[:,23]==2)
    m=MultiCritic(27,1,2)
    results={}
    key='randomized_horizon'
    for n in episodes:
        candidates=[d/f'agent-{n}' for d in runs if (d/f'agent-{n}').is_file()]
        if not candidates:
            raise FileNotFoundError(f'Missing agent-{n} in {runs}')
        ck=torch.load(candidates[-1],map_location='cpu',weights_only=True)
        assert ck['clock']['episodes']==n
        m.load_state_dict(ck['critic-weights'])
        with torch.no_grad():
            v=1-m.Q1_all(torch.Tensor(states),torch.zeros(len(states),1)).numpy()
        arr=np.c_[states[:,21:23],v]
        np.savetxt(PACKAGE/f'output/safety_{n}.csv',arr,delimiter=',',fmt='%.9g',
                   header='P,G,no_acc,no_dec',comments='')
        grid,results[n]=prep(arr)
        stem=f'{key}_{n//1000}k' if n%1000==0 else f'{key}_{n}'
        individual(root,root/key,stem,grid,results[n],'ランダム化',str(n))
    pair(root,root/key,stem,grid,results[n],'ランダム化',str(n))
    if len(episodes)==5 and all(n%10000==0 for n in episodes):
        progress(root,root/key,key,grid,results)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,action='append')
    parser.add_argument('--episodes',type=int,nargs='+',default=[100000])
    parser.add_argument('--mc',action='store_true')
    args=parser.parse_args()
    if not (args.run or args.mc): parser.error('Specify --run DIR and/or --mc')
    if args.mc: render_mc()
    if args.run: render_td3(args.run,sorted(set(args.episodes)))
    fig=figure((19,68))
    add_colorbar(fig,(2,6,2.6,56))
    save(fig,root/'colorbar/safety_probability_colorbar',root,'全手法','','','色尺度','あり','安全確率')
