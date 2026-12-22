"""Rebuild the five results figures in a NEW output directory using the frozen tables."""
import argparse
import csv
import itertools
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="New directory for the PNG and SVG files")
args = parser.parse_args()
F = args.output.resolve()
base = Path(__file__).resolve().parents[1] / "results"
if base in F.parents or base == F:
    raise ValueError("Choose a path outside results.")
F.mkdir(parents=True, exist_ok=False)

def rows(name):
    with (base / "tables" / (name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

models = {"efficientnet_v2_s":"EfficientNetV2-S", "resnet50":"ResNet-50", "densenet121":"DenseNet-121",
          "regnet_y_8gf":"RegNetY-8GF", "fastvit_sa24":"FastViT-SA24"}
splits = {"A_test":"A test", "B416":"B416"}
sizes = ["224", "448"]
I = "change_in_Exp_minus_Raw"
fp = "fixed_five"
conds = ["Exp224-DD224", "Exp448-DD448", "Exp224-Raw224", "Exp448-Raw448", I]
intervals = {(r["split"],r["scope"],r["quantity"]):r for r in rows("intervals") if r["draw_unit"]=="cluster"}
metrics = {(r["split"],r["scope"],r["condition"]):r for r in rows("metrics")}

def sw(stage):
    return [(float(a["alpha"]),float(a["geometric_pct"])) for a in rows("validation_sweep") if a["roster"]==stage]

def ci(split,key,scope=fp):
    row = intervals[split,scope,key]
    return tuple(float(row[c]) for c in ("estimate","low95","high95"))

def val(split,condition,scope,field):
    return float(metrics[split,scope,condition][field])

def sign(number):
    return f"{number:+.2f}".replace("-", "−")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ink='#142f44';teal='#00756b';blue='#265899';orange='#b64a17';muted='#4d6273';line='#d8e1e5'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.4,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':ink,'text.color':ink,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.top':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'svg.fonttype':'none','svg.hashsalt':'fklift20261217'})
def finish(fig,n):
 for ext in ['png','svg']:
  fig.savefig(F/(n+'.'+ext),facecolor='white',dpi=260,metadata={'Date':None} if ext=='svg' else {})
 plt.close(fig)
def fmt(ax,xlim,xticks,y,labels,yl):
 ax.set(xlim=xlim,xticks=xticks,ylim=yl,yticks=y,yticklabels=labels)
 ax.tick_params(axis='y',pad=8);ax.set_axisbelow(True);ax.grid(axis='x',color=line,lw=.75)
 ax.axvline(0,color='#657887',lw=1.08,zorder=1)
 for j,a in enumerate(y):
  if j%2==0:ax.axhspan(a-.42,a+.42,color='#f2f6f8',zorder=-10)
def point(ax,t,y,c,m='o',h=5.5):
 x,l,r=t
 ax.errorbar(x,y,xerr=[[x-l],[r-x]],color=c,marker=m,ms=h,elinewidth=1.9,capsize=3,capthick=1.3,zorder=3)
fig,ax=plt.subplots(figsize=(8.1,3.23))
fig.subplots_adjust(left=.072,right=.977,bottom=.205,top=.79)
for stage,color,marker,sty,cap in [('selection',blue,'o','-','Selection'),('retrospective',teal,'s','--','Final-seed check')]:
 xs,ys=zip(*sw(stage));ax.plot(xs,ys,color=color,lw=1.7,ms=4,marker=marker,label=cap,ls=sty,markeredgewidth=.5,mec='white')
ax.set(ylim=(80.1,86.15),xlim=(.025,1.65),xticks=[.05,.25,.50,.75,.90,1.25,1.60],yticks=[81,82,83,84,85,86])
ax.set_axisbelow(True);ax.grid(axis='y',color=line,lw=.75)
ax.axvline(.5,color=orange,lw=1,ls=':',zorder=0)
ax.annotate('α = 0.50',xy=(.5,85.64),xytext=(.72,85.5),color=orange,fontsize=10.6,fontweight='bold',arrowprops=dict(arrowstyle='-',color=orange,lw=1.05,shrinkB=5))
ax.set_xlabel('Expansion per side (α)',labelpad=7)
fig.text(.02,.922,'A validation    /    Geometric mean of Macro-F1 (%)',fontsize=10.2,fontweight='bold')
ax.legend(loc='lower left',bbox_to_anchor=(.028,.006),frameon=False,ncol=2,fontsize=9.6,columnspacing=1.1)
finish(fig,'01_validation')
fig,axes=plt.subplots(1,2,figsize=(8.25,3.22))
fig.subplots_adjust(left=.163,right=.982,bottom=.22,top=.83,wspace=.18)
labels=['A test    224','A test    448','B416      224','B416      448'];yy=[3,2,1,0]
for j,(a,b,c,ticks,xlim) in enumerate(zip(axes,['DD','Raw'],[0,2],[[0,5,10,15,20,25],[-2,0,2,4,6]],[(-1.4,27.3),(-2.4,7.4)])):
 fmt(a,xlim,ticks,yy,labels if j==0 else ['']*4,(-.52,3.5))
 a.set_title('Exp − '+b,fontsize=12.5,loc='left',weight='bold',pad=10)
 for (d,v),y in zip(itertools.product(splits,range(2)),yy):
  vv=ci(d,conds[c+v]);col=blue if d=='A_test' else teal
  point(a,vv,y,col,'o' if v==0 else 's')
  a.annotate(sign(vv[0]),(vv[0],y),ha='center',xytext=(0,8),textcoords='offset points',color=col,fontsize=9.6,fontweight='bold')
 a.tick_params(axis='x',pad=7)
fig.text(.55,.035,'Paired difference in Macro-F1 (percentage points)',ha='center',fontsize=10.5,color=muted)
finish(fig,'02_paired_contrasts')
fig,axes=plt.subplots(1,2,figsize=(8.30,3.69))
fig.subplots_adjust(left=.232,right=.987,bottom=.185,top=.872,wspace=.125)
yy=[5,4,3,2,1,0]
for j,(d,a) in enumerate(zip(splits,axes)):
 fmt(a,(-13.5,13.5),[-12,-6,0,6,12],yy,[*models.values(),'Five-model mean'] if j==0 else ['']*6,(-.6,5.57))
 a.set_title(splits[d],weight='bold',loc='left',fontsize=12,pad=9)
 for m,y in zip([*models,fp],yy):
  vv=ci(d,I,m);col=ink if m==fp else [blue,teal][j]
  point(a,vv,y,col,'D' if m==fp else 'o',6.2 if m==fp else 5.5)
  xpos=12.5 if vv[0]<0 else -12.5
  a.text(xpos,y,sign(vv[0]),va='center',ha='right' if xpos>0 else 'left',fontsize=9.1,color=col,fontweight='bold' if m==fp else 'normal')
 if not j:a.get_yticklabels()[-1].set_fontweight('bold')
 a.axhline(.5,lw=.9,color=muted)
 a.tick_params(axis='x',pad=7.5)
fig.text(.60,.03,'Change in Exp − Raw from 224 to 448 px (pp)',ha='center',color=muted,fontsize=10.5)
finish(fig,'03_resolution_by_architecture')
fig,axes=plt.subplots(1,2,figsize=(8.15,2.92))
fig.subplots_adjust(left=.12,right=.972,bottom=.25,top=.76,wspace=.14)
for j,(z,a) in enumerate(zip(sizes,axes)):
 a.set(xlim=(27,105),xticks=[40,50,60,70,80,90,100],ylim=(-.46,2.46),yticks=[2,1,0],yticklabels=['DD','Raw','Exp'] if j==0 else ['']*3)
 a.set_axisbelow(True);a.grid(axis='x',lw=.75,color=line)
 a.set_title(z+' px',loc='left',fontweight='bold',fontsize=12,pad=9)
 a.tick_params(axis='y',pad=7)
 for i,v in zip([2,1,0],['DD','Raw','Exp']):
  vals=[val('B416',v+z,fp,c+'_recall_pct') for c in ['loaded','empty']]
  a.plot(vals,[i,i],color='#acbcc8',lw=1.6,zorder=1)
  for u,(xx,col,m) in enumerate(zip(vals,[teal,orange],['o','s'])):
   a.plot(xx,i,marker=m,ms=6.7,color=col,zorder=2)
   a.annotate(f'{xx:.1f}',(xx,i),xytext=(-6 if xx<vals[1-u] else 6,0),textcoords='offset points',ha='right' if xx<vals[1-u] else 'left',va='center',fontsize=9.2,color=col,fontweight='bold')
fig.legend([Line2D([0],[0],color=c,marker=m,lw=0,markersize=7) for c,m in [(teal,'o'),(orange,'s')]],['Loaded','Empty'],frameon=False,ncol=2,loc='upper right',bbox_to_anchor=(.985,.999),columnspacing=1,handlelength=1)
fig.text(.12,.913,'B416    /    Class recall',weight='bold',fontsize=11.2)
fig.text(.55,.038,'Mean recall across the five classifiers (%)',ha='center',color=muted,fontsize=10.5)
finish(fig,'04_class_recall')

# DD to Exp at inference, keeping the training recipe and fitted weights fixed.
from matplotlib.patches import Patch

changes = {}
for table in ("contrasts", "posthoc"):
    with (base / "crossed" / (table + ".csv")).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["scope"] == fp:
                changes[row["split"], row["resolution"], row["contrast"]] = [
                    float(row[k]) for k in ("estimate_pp", "low95", "high95")]

series = [
    ("DE-DD", "Trained on DD", "#bf521d", "#a83f12", None),
    ("EE-ED", "Trained on Exp", "#087b73", "#00635b", None),
    ("RE-RD", "Trained on Raw", "#bed1e6", "#2a5584", "//"),
]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.15), sharey=True)
fig.subplots_adjust(left=.088, right=.981, bottom=.118, top=.754, wspace=.09)
for ax, (split, title) in zip(axes, [("A_test", "Dataset A  ·  Internal test"),
                                     ("B416", "Dataset B  ·  External test")]):
    ax.set(xlim=(-.49, 1.49), ylim=(-12.8, 14.5), xticks=[0, 1],
           xticklabels=["224 px", "448 px"], yticks=[-10, -5, 0, 5, 10])
    ax.set_title(title, weight="bold", fontsize=12.2, pad=10)
    ax.tick_params(axis="x", pad=7, labelcolor=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=line, lw=.8)
    ax.axhline(0, color=ink, lw=1)
    for k, (contrast, _, fill, edge, stripe) in enumerate(series):
        for j, size in enumerate(sizes):
            v, lo, hi = changes[split, size, contrast]
            x = j + (k - 1) * .285
            ax.bar(x, v, width=.222, facecolor=fill, edgecolor=edge, linewidth=.55, hatch=stripe)
            ax.errorbar(x, v, yerr=[[v-lo], [hi-v]], color="#263949", fmt="none", lw=1.2, capsize=4)
            ax.annotate(sign(v), (x, hi if v > 0 else lo), xytext=(0, 4 if v > 0 else -4),
                        textcoords="offset points", ha="center", va="bottom" if v > 0 else "top",
                        fontsize=10.2, fontweight="bold", color=edge)
axes[0].set_ylabel("Change in mean Macro-F1 (pp)", color=ink, labelpad=9)
fig.legend(handles=[Patch(facecolor=fc, edgecolor=ec, label=label, hatch=pat, lw=.6)
                    for _, label, fc, ec, pat in series], ncol=3, loc="upper center",
           bbox_to_anchor=(.53, .995), frameon=False, handlelength=1.65, handletextpad=.64)
finish(fig, "05_inference_switch")
