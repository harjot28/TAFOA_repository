import os
OUTDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.family']='DejaVu Sans'
boxes=[("Input","24 h × 1\nstandardized traffic\nof one site","#E8EEF7","#1F3A6B"),
("LSTM layer 1","50 units\nreturn sequences\n10,400 parameters","#D6E4F5","#1F3A6B"),
("Dropout","rate 0.2","#F3F3F3","#555555"),
("LSTM layer 2","50 units\nlast state only\n20,200 parameters","#D6E4F5","#1F3A6B"),
("Dropout","rate 0.2","#F3F3F3","#555555"),
("Dense","20 units, linear\n1,020 parameters","#DCEFE0","#1F6B2E"),
("Output","forecast for the\nnext 20 hours","#E8EEF7","#1F3A6B")]
n=len(boxes); w=1.55; gap=0.55; h=1.5
fig,ax=plt.subplots(figsize=(13,3.1),dpi=300)
x=0.2
cent=[]
for t,s,fc,ec in boxes:
    ax.add_patch(FancyBboxPatch((x,0.55),w,h,boxstyle="round,pad=0.02,rounding_size=0.12",fc=fc,ec=ec,lw=1.6))
    ax.text(x+w/2,0.55+h*0.70,t,ha='center',va='center',fontsize=11.5,fontweight='bold',color=ec)
    ax.text(x+w/2,0.55+h*0.33,s,ha='center',va='center',fontsize=8.6,color='#222222',linespacing=1.35)
    cent.append(x); x+=w+gap
for i in range(n-1):
    a=cent[i]+w+0.03; b=cent[i+1]-0.03
    ax.add_patch(FancyArrowPatch((a,1.3),(b,1.3),arrowstyle='-|>',mutation_scale=16,lw=1.6,color='#333333'))
ax.text(cent[1]+w+0.0,0.18,"Total trainable parameters: 31,620",ha='center',fontsize=9.5,color='#1F3A6B',fontweight='bold') if False else None
ax.text((cent[0]+cent[-1]+w)/2,0.22,"Total trainable parameters: 31,620   |   Adam, learning rate 0.001, MSE loss",ha='center',fontsize=9.5,color='#1F3A6B')
ax.set_xlim(0,x-gap+0.2); ax.set_ylim(0,2.35); ax.axis('off')
plt.subplots_adjust(left=0.005,right=0.995,top=0.99,bottom=0.01)
plt.savefig(os.path.join(OUTDIR,'Figure4_stacked_LSTM.png'),dpi=300)
plt.savefig(os.path.join(OUTDIR,'Figure4_stacked_LSTM.pdf'))
plt.savefig(os.path.join(OUTDIR,'Figure4_stacked_LSTM.svg'))
