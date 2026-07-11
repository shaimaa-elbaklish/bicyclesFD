"""
The Bicycle Fundamental Diagram: Empirical Insights into Bicycle Flow for Sustainable Urban Mobility
-------------------------------------------
Authors:        Shaimaa K. El-Baklish, Ying-Chuan Ni, Kevin Riehl, Anastasios Kouvelas, Michail A. Makridis
Organization:   ETH Zürich, Switzerland, IVT - Institute for Transportation Planning and Systems
Development:    2025
Submitted to:   JOURNAL
-------------------------------------------
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ── global font sizes ─────────────────────────────────────────────────────────
FS_TITLE   = 16   # subplot titles (a), (b), ...
FS_LABEL   = 14   # axis labels, R_x, R_y, dx_min, dx_max, w_b
FS_ANNOT   = 13   # s_i, d_i, delta_t, volume label, CCW
FS_CYCLIST = 12   # cyclist name labels
FS_TICK    = 11   # axis tick labels (panel e)
FS_LEGEND  = 11   # legend entries
FS_ISOCON  = 11   # safety ellipse iso-contour labels

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def polar_to_cart(px, py):
    return np.array([py*np.cos(px), py*np.sin(px)])

def arc_length(px_i, py_i, px_j, py_j):
    return 0.5*(py_i+py_j)*(px_j-px_i)

def bezier_curve(p0, p1, ctrl, n=50):
    t = np.linspace(0,1,n)[:,None]
    return (1-t)**2*p0 + 2*(1-t)*t*ctrl + t**2*p1

def forward_ellipse(ego_px, ego_py, R_x_rad, R_y, n_points=300):
    t  = np.linspace(-np.pi/2, np.pi/2, n_points)
    px = ego_px + R_x_rad*np.cos(t)
    py = ego_py + R_y*np.sin(t)
    return py*np.cos(px), py*np.sin(px)

def draw_cyclist(ax, px, py, color, alpha=1.0, zorder=6, w_bike=0.8, l_bike=2.0):
    pos = polar_to_cart(px, py)
    tang = np.degrees(np.arctan2(py*np.cos(px), -py*np.sin(px)))
    hl=l_bike/2; hw=w_bike/2
    def rot(v, deg):
        r=np.deg2rad(deg)
        return np.array([[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]])@v
    fwd=rot(np.array([1.,0.]),tang); lat=rot(np.array([0.,1.]),tang)
    front=pos+fwd*hl; back=pos-fwd*hl; right=pos+lat*hw; left=pos-lat*hw
    dx=[front[0],right[0],back[0],left[0],front[0]]
    dy=[front[1],right[1],back[1],left[1],front[1]]
    if color=='gray': face='#cccccc';edge='#999999';hc='#999999';lc='#999999'
    else: face='white';edge=color;hc=color;lc=color
    ax.fill(dx,dy,color=face,alpha=alpha*0.35,zorder=zorder)
    ax.plot(dx,dy,color=edge,lw=1.6,alpha=alpha,zorder=zorder+1)
    hp=pos+fwd*hl*0.1
    ax.plot(*hp,'o',color=hc,ms=6,alpha=alpha,zorder=zorder+3)
    hbl=pos+fwd*hl*0.5-lat*hw*0.5; hbr=pos+fwd*hl*0.5+lat*hw*0.5
    ax.plot([hbl[0],hbr[0]],[hbl[1],hbr[1]],color=lc,lw=1.4,alpha=alpha,zorder=zorder+2)
    ib=bezier_curve(hbl,hbr,hp-fwd*hl*0.5,n=10)
    ob=bezier_curve(hbl,hbr,hp-fwd*hl*1.2,n=10)
    rx=np.concatenate([ib[:,0],ob[::-1,0]]); ry=np.concatenate([ib[:,1],ob[::-1,1]])
    ax.fill(rx,ry,color=lc,alpha=alpha*0.7,zorder=zorder+1,edgecolor=edge,linewidth=1.4)
    ax.plot([front[0],back[0]],[front[1],back[1]],color=lc,lw=1.4,alpha=alpha,zorder=zorder)
    return pos

def draw_track(ax, t_min, t_max):
    tf=np.linspace(t_min,t_max,400)
    cox=r_outer*np.cos(tf); coy=r_outer*np.sin(tf)
    cix=r_inner*np.cos(tf[::-1]); ciy=r_inner*np.sin(tf[::-1])
    ax.fill(np.concatenate([cox,cix]),np.concatenate([coy,ciy]),
            color='#ececec',zorder=0,alpha=0.7)
    for r in [r_inner,r_outer]:
        ax.plot(r*np.cos(tf),r*np.sin(tf),color='#333333',lw=2.0,zorder=2)

def draw_ccw(ax, dr=1.5):
    cr=r_outer+dr
    ct=np.linspace(np.deg2rad(70),np.deg2rad(100),40)
    cx=cr*np.cos(ct); cy=cr*np.sin(ct)
    ax.plot(cx,cy,color='#555555',lw=1.5,zorder=5)
    ax.annotate('',xy=(cx[-1],cy[-1]),xytext=(cx[-2],cy[-2]),
                arrowprops=dict(arrowstyle='->',color='#555555',lw=1.5,mutation_scale=12))
    mid=len(cx)//2
    ax.text(cx[mid],cy[mid]+0.25,'CCW',color='#555555',
            fontsize=FS_ANNOT,ha='center',style='italic',fontweight='bold')

def clabel(ax, px, py, txt, color, dx=0., dy=0.7):
    pos=polar_to_cart(px,py)
    ax.text(pos[0]+dx,pos[1]+dy,txt,color=color,fontsize=FS_CYCLIST,
            ha='center',fontweight='bold',zorder=10,
            bbox=dict(boxstyle='round,pad=0.18',fc='none',ec='none',alpha=0.85))

def draw_bbox(ax, ego_px, ldr_px, py_min, py_max, color='#8e44ad'):
    n=60
    tf=np.linspace(ego_px,ldr_px,n); tb=np.linspace(ldr_px,ego_px,n)
    bcx=py_min*np.cos(tf); bcy=py_min*np.sin(tf)
    tcx=py_max*np.cos(tb); tcy=py_max*np.sin(tb)
    bbx=np.concatenate([bcx,tcx]); bby=np.concatenate([bcy,tcy])
    ax.fill(bbx,bby,color=color,alpha=0.15,zorder=3)
    ax.plot(np.append(bbx,bbx[0]),np.append(bby,bby[0]),
            color=color,lw=1.3,ls='--',alpha=0.6,zorder=4)

def draw_vis(ax):
    nv=80
    tv=np.linspace(ego_px+dx_min,ego_px+dx_max,nv)
    il=ego_py-lat_tol; ol=ego_py+lat_tol
    bx=il*np.cos(tv); by=il*np.sin(tv)
    tx=ol*np.cos(tv[::-1]); ty=ol*np.sin(tv[::-1])
    ax.fill(np.concatenate([bx,tx]),np.concatenate([by,ty]),
            color='#4a90d9',alpha=0.15,zorder=3)
    tl=np.linspace(ego_px,ego_px+dx_max,nv)
    for rl in [il,ol]:
        ax.plot(rl*np.cos(tl),rl*np.sin(tl),color='#4a90d9',lw=1.5,zorder=5)
    aw=ego_px+dx_max
    pi=polar_to_cart(aw,il); po=polar_to_cart(aw,ol)
    ax.annotate('',xy=po,xytext=pi,
                arrowprops=dict(arrowstyle='<->',color='k',lw=1.4,mutation_scale=10),zorder=9)
    ax.text(po[0],(po[1]+pi[1])/2-0.1,r'$w_b$',
            color='k',fontsize=FS_LABEL,ha='right',va='center',fontweight='bold')
    # dx_min
    dmr=il-2; tdm=np.linspace(ego_px,ego_px+dx_min,30)
    dmx=dmr*np.cos(tdm); dmy=dmr*np.sin(tdm)
    ax.plot(dmx,dmy,color='#4a90d9',lw=1.5,zorder=9)
    ax.annotate('',xy=(dmx[1],dmy[1]),xytext=(dmx[0],dmy[0]),
                arrowprops=dict(arrowstyle='<-',color='#4a90d9',lw=1.5,mutation_scale=10))
    ax.annotate('',xy=(dmx[-2],dmy[-2]),xytext=(dmx[-1],dmy[-1]),
                arrowprops=dict(arrowstyle='<-',color='#4a90d9',lw=1.5,mutation_scale=10))
    mi=len(dmx)//2
    ax.text(dmx[mi]-0.3,dmy[mi]-0.1,r'$\Delta x^P_{\min}$',
            color='#4a90d9',fontsize=FS_LABEL,fontweight='bold',ha='center',va='top')
    # dx_max
    dMr=il-4; tdM=np.linspace(ego_px,ego_px+dx_max,80)
    dMx=dMr*np.cos(tdM); dMy=dMr*np.sin(tdM)
    ax.plot(dMx,dMy,color='#4a90d9',lw=1.5,zorder=9)
    ax.annotate('',xy=(dMx[1],dMy[1]),xytext=(dMx[0],dMy[0]),
                arrowprops=dict(arrowstyle='<-',color='#4a90d9',lw=1.5,mutation_scale=10))
    ax.annotate('',xy=(dMx[-2],dMy[-2]),xytext=(dMx[-1],dMy[-1]),
                arrowprops=dict(arrowstyle='<-',color='#4a90d9',lw=1.5,mutation_scale=10))
    mi2=len(dMx)//2
    ax.text(dMx[mi2],dMy[mi2]-0.25,r'$\Delta x^P_{\max}$',
            color='#4a90d9',fontsize=FS_LABEL,fontweight='bold',ha='center',va='top')
    for ang,ar in [(ego_px+dx_min,dmr),(ego_px+dx_max,dMr)]:
        pi2=polar_to_cart(ang,ol); po2=polar_to_cart(ang,ar)
        ax.plot([pi2[0],po2[0]],[pi2[1],po2[1]],color='#4a90d9',lw=1.3,ls='--',alpha=0.7,zorder=5)
    pi3=polar_to_cart(ego_px,il); po3=polar_to_cart(ego_px,dMr)
    ax.plot([pi3[0],po3[0]],[pi3[1],po3[1]],color='#4a90d9',lw=1.3,ls='--',alpha=0.7,zorder=5)

# ── shared parameters ─────────────────────────────────────────────────────────
r_inner=10.; r_outer=r_inner+3.
theta_min=np.deg2rad(30); theta_max=np.deg2rad(120)
ego_px=np.deg2rad(55); ego_py=(r_inner+r_outer)/2
K=2; R_x=np.deg2rad(60); R_y=1.0
R_x_s=3.67/ego_py; R_y_s=0.6/ego_py
dx_min=np.deg2rad(5); dx_max=np.deg2rad(60)
w_b=0.8; lat_tol=w_b/2

# ── cyclist casts ─────────────────────────────────────────────────────────────
cyclists_a = {
    'VL': (np.deg2rad(76), ego_py-0.2),
    'N1': (np.deg2rad(67), ego_py+0.5),
    'C1': (np.deg2rad(88), ego_py+0.15),
    'O1': (np.deg2rad(42), ego_py-0.7),
    'O2': (np.deg2rad(105),ego_py-1.0),
}
cyclists_b = cyclists_a.copy()
cyclists_c = {
    'LC': (ego_px+dx_max+np.deg2rad(10), ego_py-0.1),
    'A':  (ego_px+np.deg2rad(25), ego_py+1.0),
    'B':  (ego_px+np.deg2rad(40), ego_py-1.0),
    'O1': (ego_px-np.deg2rad(13), ego_py-0.7),
    'O2': (ego_px+np.deg2rad(80), ego_py-1.0),
}
cyclists_d = {
    'LC': (ego_px+np.pi, ego_py+0.1),
    'A':  (ego_px+np.deg2rad(25), ego_py+1.0),
    'B':  (ego_px+np.deg2rad(40), ego_py-1.0),
    'O1': (ego_px-np.deg2rad(13), ego_py-0.7),
    'O2': (ego_px+np.deg2rad(80), ego_py-1.0),
}

def in_filter(px,py):
    dx=px-ego_px; dy=abs(py-ego_py)
    return dx>0 and (dx/R_x)**2+(dy/R_y)**2<=1
def safety_dist(px,py):
    dxm=arc_length(ego_px,ego_py,px,py); dy=abs(py-ego_py)
    return (dxm/3.67)**2+(dy/0.6)**2
def in_p1(px,py):
    return dx_min<=px-ego_px<=dx_max and abs(py-ego_py)<=lat_tol
def p2_leader(cyclists):
    ahead={k:v for k,v in cyclists.items() if v[0]-ego_px>=dx_min}
    return min(ahead,key=lambda k:safety_dist(*ahead[k])) if ahead else None

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE LAYOUT
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(24, 12), layout="constrained")
gs  = gridspec.GridSpec(2, 3,
                        width_ratios=[1, 1, 1.5],
                        height_ratios=[1, 1],
                        hspace=0.05, wspace=0.05)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_d = fig.add_subplot(gs[0:2, 2])
ax_c = fig.add_subplot(gs[1, 0])
ax_e = fig.add_subplot(gs[1, 1], projection='3d')

for ax in [ax_a, ax_b, ax_c, ax_d]:
    ax.set_aspect('equal'); ax.axis('off')
fig.patch.set_facecolor('white')

# ══════════════════════════════════════════════════════════════════════════════
# PANEL (a)
# ══════════════════════════════════════════════════════════════════════════════
draw_track(ax_a, theta_min, theta_max)
cyclists=cyclists_a
candidates={k:v for k,v in cyclists.items() if in_filter(*v)}
ranked=sorted(candidates.items(),key=lambda x:safety_dist(*x[1]))
selected=dict(ranked[:K])
outside={k:v for k,v in cyclists.items() if k not in candidates}
in_not_sel={k:v for k,v in candidates.items() if k not in selected}
vl_key=max(selected,key=lambda k:selected[k][0])
neighbours={k:v for k,v in selected.items() if k!=vl_key}
vl_px,vl_py=selected[vl_key]

fex,fey=forward_ellipse(ego_px,ego_py,R_x,R_y)
ax_a.plot(fex,fey,color='#4a90d9',lw=2.0,zorder=4)
ax_a.fill(fex,fey,color='#4a90d9',alpha=0.10,zorder=3)

for level,ls,alpha,elabel,ddx,ddy in [
        (0.5,':',0.8,r'$0.5$',0.5,-0.5),
        (1.0,'--',0.8,r'$1$',0.6,-0.5),
        (2.0,'-.',0.8,r'$2$',0.3,0.4)]:
    fsx,fsy=forward_ellipse(ego_px,ego_py,R_x_s*np.sqrt(level),R_y_s*np.sqrt(level)*ego_py)
    ax_a.plot(fsx,fsy,color='#e07b39',lw=1.4,ls=ls,alpha=alpha,zorder=4)
    tip=polar_to_cart(ego_px+R_x_s*np.sqrt(level),ego_py)
    ax_a.text(tip[0]+ddx,tip[1]+ddy,elabel,color='#e07b39',fontsize=FS_ISOCON,
              ha='left',va='top',zorder=5,
              bbox=dict(boxstyle='round,pad=0.1',fc='white',ec='none',alpha=0.8))

for k,(px,py) in outside.items(): draw_cyclist(ax_a,px,py,'gray',alpha=0.5,zorder=5)
for k,(px,py) in in_not_sel.items(): draw_cyclist(ax_a,px,py,'gray',alpha=0.7,zorder=5)
for k,(px,py) in neighbours.items(): draw_cyclist(ax_a,px,py,'#24730a',zorder=6)
draw_cyclist(ax_a,vl_px,vl_py,'#c0392b',zorder=6)
draw_cyclist(ax_a,ego_px,ego_py,'black',zorder=7)

all_py=[ego_py]+[v[1] for v in selected.values()]
draw_bbox(ax_a,ego_px,vl_px,min(all_py),max(all_py))

rxr=ego_py-R_y-1.5; trx=np.linspace(ego_px,ego_px+R_x,80)
rxcx=rxr*np.cos(trx); rxcy=rxr*np.sin(trx)
ax_a.plot(rxcx,rxcy,color='#4a90d9',lw=1.5,zorder=9)
ax_a.annotate('',xy=(rxcx[1],rxcy[1]),xytext=(rxcx[0],rxcy[0]),
              arrowprops=dict(arrowstyle='<-',color='#4a90d9',lw=1.5,mutation_scale=10))
ax_a.annotate('',xy=(rxcx[-2],rxcy[-2]),xytext=(rxcx[-1],rxcy[-1]),
              arrowprops=dict(arrowstyle='<-',color='#4a90d9',lw=1.5,mutation_scale=10))
mi2=len(rxcx)//2
ax_a.text(rxcx[mi2],rxcy[mi2]-0.25,r'$R_x$',
          color='#4a90d9',fontsize=FS_LABEL,fontweight='bold',ha='center',va='top')
for ang in [ego_px,ego_px+R_x]:
    pi=polar_to_cart(ang,ego_py); po=polar_to_cart(ang,rxr)
    ax_a.plot([pi[0],po[0]],[pi[1],po[1]],color='#4a90d9',lw=1.0,ls='--',alpha=0.5,zorder=5)

rye=polar_to_cart(ego_px+R_x,ego_py+R_y); rys=polar_to_cart(ego_px+R_x,ego_py)
ax_a.annotate('',xy=rye,xytext=rys,
              arrowprops=dict(arrowstyle='<->',color='#4a90d9',lw=1.5,mutation_scale=10))
ax_a.text(rye[0]-0.5,(rye[1]+rys[1])/2-0.4,r'$R_y$',
          color='#4a90d9',fontsize=FS_LABEL,fontweight='bold',va='center')

# clabel(ax_a,ego_px,ego_py,'Cyclist $i$\n(ego)','black',dx=2.1,dy=1)
# clabel(ax_a,vl_px,vl_py,'Virtual\nleader $L_i$','#c0392b',dx=0.6,dy=2)
# for k,(px,py) in neighbours.items(): clabel(ax_a,px,py,'Neighbour\n($K=2$)','#24730a',dx=1.6,dy=0.8)
# for k,(px,py) in in_not_sel.items(): clabel(ax_a,px,py,'Candidate\n(not selected)','#777777',dx=-0.4,dy=1.5)
draw_ccw(ax_a)
ax_a.set_title('(a)',fontsize=FS_TITLE,fontweight='bold',pad=8)
leg_a=[
    mpatches.Patch(facecolor='black',  edgecolor='black',  label='Ego cyclist $i$'),
    mpatches.Patch(facecolor='#c0392b',edgecolor='#c0392b',label='Virtual leader $L_i$'),
    mpatches.Patch(facecolor='#24730a',edgecolor='#24730a',label=f'Neighbour ($K={K}$)'),
    mpatches.Patch(facecolor='#999999',edgecolor='#999999',label='Outside / not selected'),
    mpatches.Patch(facecolor='#4a90d9',alpha=0.3,edgecolor='#4a90d9',label='Visibility filter ellipse'),
    Line2D([0],[0],color='#e07b39',lw=1.4,ls='--',label='Safety ellipse ($e_{ij}$)'),
    mpatches.Patch(facecolor='#8e44ad',alpha=0.3,edgecolor='#8e44ad',label=r'Bounding box $s_i(t)\times d_i(t)$'),
]
ax_a.legend(handles=leg_a,loc='lower left',bbox_to_anchor=(0,-0.4),fontsize=FS_LEGEND,
            framealpha=0.93,edgecolor='#cccccc',ncols=2)

# ══════════════════════════════════════════════════════════════════════════════
# PANEL (b)
# ══════════════════════════════════════════════════════════════════════════════
draw_track(ax_b,theta_min,theta_max)
draw_vis(ax_b)
cyclists=cyclists_b
p1v={k:v for k,v in cyclists.items() if in_p1(*v)}
p1i={k:v for k,v in cyclists.items() if k not in p1v}
p1lk=min(p1v,key=lambda k:p1v[k][0]) if p1v else None
for k,(px,py) in p1i.items(): draw_cyclist(ax_b,px,py,'gray',alpha=0.5,zorder=5)
for k,(px,py) in p1v.items(): draw_cyclist(ax_b,px,py,'#c0392b' if k==p1lk else 'gray',zorder=6)
draw_cyclist(ax_b,ego_px,ego_py,'black',zorder=7)
if p1lk:
    lpx,lpy=p1v[p1lk]
    draw_bbox(ax_b,ego_px,lpx,min(ego_py,lpy),max(ego_py,lpy))
    clabel(ax_b,lpx,lpy,'Leader $L_i$','#c0392b',dy=0.8,dx=0.4)
clabel(ax_b,ego_px,ego_py,'Cyclist $i$\n(ego)','black',dx=2.1,dy=1)
draw_ccw(ax_b)
ax_b.set_title('(b)',fontsize=FS_TITLE,fontweight='bold',pad=8)
leg_b=[
    mpatches.Patch(facecolor='#c0392b',edgecolor='#c0392b',label='Leader $L_i$'),
    # mpatches.Patch(facecolor='#999999',edgecolor='#999999',label='Outside visibility region'),
    mpatches.Patch(facecolor='#4a90d9',alpha=0.3,edgecolor='#4a90d9',
                   label=r'Visibility region $[\Delta x^P_{\min},\Delta x^P_{\max}]\times w_b$'),
]
ax_b.legend(handles=leg_b,loc='lower left',bbox_to_anchor=(0,-0.2),fontsize=FS_LEGEND,
            framealpha=0.93,edgecolor='#cccccc',ncols=2)

# ══════════════════════════════════════════════════════════════════════════════
# PANEL (c)
# ══════════════════════════════════════════════════════════════════════════════
draw_track(ax_c,theta_min,np.deg2rad(145))
draw_vis(ax_c)
cyclists=cyclists_c
p2lkc=p2_leader(cyclists)
for k,(px,py) in cyclists.items():
    if k==p2lkc: draw_cyclist(ax_c,px,py,'#c0392b',zorder=6)
    elif k=='LC': draw_cyclist(ax_c,px,py,'#e07b39',zorder=6)
    else: draw_cyclist(ax_c,px,py,'gray',alpha=0.5,zorder=5)
draw_cyclist(ax_c,ego_px,ego_py,'black',zorder=7)
if p2lkc:
    lpx,lpy=cyclists[p2lkc]
    draw_bbox(ax_c,ego_px,lpx,min(ego_py,lpy),max(ego_py,lpy))
    clabel(ax_c,lpx,lpy,'Leader $L_i$','#c0392b',dy=0.8,dx=0.4)
clabel(ax_c,ego_px,ego_py,'Cyclist $i$\n(ego)','black',dx=2.1,dy=1)
draw_ccw(ax_c, dr=2)
ax_c.set_title('(c)',fontsize=FS_TITLE,fontweight='bold',pad=8)
leg_c=[
    mpatches.Patch(facecolor='#e07b39',edgecolor='#e07b39',
                   label=r'Lat. coincident (beyond $\Delta x^P_{\max}$)'),
]
ax_c.legend(handles=leg_c,loc='lower center',fontsize=FS_LEGEND,bbox_to_anchor=(0.5,-0.12),
            framealpha=0.93,edgecolor='#cccccc',ncols=2)

# ══════════════════════════════════════════════════════════════════════════════
# PANEL (d)
# ══════════════════════════════════════════════════════════════════════════════
draw_track(ax_d,theta_min,np.deg2rad(250))
draw_vis(ax_d)
cyclists=cyclists_d
p2lkd=p2_leader(cyclists)
for k,(px,py) in cyclists.items():
    if k==p2lkd: draw_cyclist(ax_d,px,py,'#c0392b',zorder=6)
    elif k=='LC': draw_cyclist(ax_d,px,py,'#e07b39',zorder=6)
    else: draw_cyclist(ax_d,px,py,'gray',alpha=0.5,zorder=5)
draw_cyclist(ax_d,ego_px,ego_py,'black',zorder=7)
if p2lkd:
    lpx,lpy=cyclists[p2lkd]
    draw_bbox(ax_d,ego_px,lpx,min(ego_py,lpy),max(ego_py,lpy))
    clabel(ax_d,lpx,lpy,'Leader $L_i$','#c0392b',dy=0.8,dx=0.4)
clabel(ax_d,ego_px,ego_py,'Cyclist $i$\n(ego)','black',dx=2.1,dy=1)
draw_ccw(ax_d, dr=-8)
ax_d.set_title('(d)',fontsize=FS_TITLE,fontweight='bold',pad=8)
leg_d=[
    mpatches.Patch(facecolor='#e07b39',edgecolor='#e07b39',
                   label='Lat. coincident ($\\sim$180° away)'),
]
ax_d.legend(handles=leg_d,loc='center',fontsize=FS_LEGEND,
            framealpha=0.93,edgecolor='#cccccc',ncols=2)

# ══════════════════════════════════════════════════════════════════════════════
# PANEL (e) — 3D volume
# ══════════════════════════════════════════════════════════════════════════════
pos_t0={'ego':(0.0,0.5),'L_i':(3.1,0.4),'N1':(2.0,1.3),'N2':(1.4,-0.1)}
dt=0.1
vel={'ego':(3.8,0.01),'L_i':(4.1,-0.02),'N1':(3.9,0.1),'N2':(4.0,-0.2)}
pos_t1={k:(pos_t0[k][0]+vel[k][0]*dt, pos_t0[k][1]+vel[k][1]*dt) for k in pos_t0}
t0,t1=0.0,dt

def bbox3(pos):
    s=pos['L_i'][0]; ys=[v[1] for v in pos.values()]
    return s,min(ys),max(ys)

s0,y0mn,y0mx=bbox3(pos_t0)
s1,y1mn,y1mx=bbox3(pos_t1)
hl_b,hw_b=0,0

P=np.array([
    [-hl_b,y0mn-hw_b,t0],[s0+hl_b,y0mn-hw_b,t0],
    [s0+hl_b,y0mx+hw_b,t0],[-hl_b,y0mx+hw_b,t0],
    [-hl_b,y1mn-hw_b,t1],[s1+hl_b,y1mn-hw_b,t1],
    [s1+hl_b,y1mx+hw_b,t1],[-hl_b,y1mx+hw_b,t1],
])
faces=[
    [P[0],P[1],P[2],P[3]],[P[4],P[5],P[6],P[7]],
    [P[0],P[1],P[5],P[4]],[P[3],P[2],P[6],P[7]],
    [P[0],P[3],P[7],P[4]],[P[1],P[2],P[6],P[5]],
]
poly=Poly3DCollection(faces,facecolor='#8e44ad',alpha=0.12,edgecolor='#8e44ad',linewidth=1.2)
ax_e.add_collection3d(poly)

bb0=[[-hl_b,y0mn-hw_b,t0],[s0+hl_b,y0mn-hw_b,t0],
     [s0+hl_b,y0mx+hw_b,t0],[-hl_b,y0mx+hw_b,t0],[-hl_b,y0mn-hw_b,t0]]
ax_e.plot([c[0] for c in bb0],[c[1] for c in bb0],[c[2] for c in bb0],
          color='#8e44ad',lw=2.0,ls='-',zorder=5)

bb1=[[-hl_b,y1mn-hw_b,t1],[s1+hl_b,y1mn-hw_b,t1],
     [s1+hl_b,y1mx+hw_b,t1],[-hl_b,y1mx+hw_b,t1],[-hl_b,y1mn-hw_b,t1]]
ax_e.plot([c[0] for c in bb1],[c[1] for c in bb1],[c[2] for c in bb1],
          color='#8e44ad',lw=1.5,ls='--',zorder=5)

colors3={'ego':'black','L_i':'#c0392b','N1':'#24730a','N2':'#24730a'}
labels3={'ego':'Ego $i$','L_i':'$L_i$','N1':'$N_1$','N2':'$N_2$'}
sizes3={'ego':60,'L_i':60,'N1':50,'N2':50}
dys_fdt={'ego':(-0.4,0.65),'L_i':(0.25,0.7),'N1':(-0.2,1.0),'N2':(0.2,1.2)}
for key,(x,y) in pos_t0.items():
    ax_e.scatter([x],[y],[t0],color=colors3[key],s=sizes3[key],zorder=6,depthshade=False)
for key,(x,y) in pos_t1.items():
    ax_e.scatter([x],[y],[t1],color=colors3[key],s=sizes3[key],zorder=6,depthshade=False,alpha=0.6)
    x0,y0=pos_t0[key]
    ax_e.plot([x0,x],[y0,y],[t0,t1],color=colors3[key],lw=1.2,ls='-',alpha=0.6)
    dy,fdt=dys_fdt[key]
    ax_e.text(0.5*(x0+x),0.5*(y0+y)+dy,t0+dt*fdt,labels3[key],
              fontsize=FS_CYCLIST,color=colors3[key],ha='center',va='top',fontweight='bold')

# s_i(t)
ax_e.plot([-hl_b,s0+hl_b],[y0mn-hw_b-0.2,y0mn-hw_b-0.2],[t0,t0],color='#8e44ad',lw=1.5,zorder=9)
ax_e.plot([-hl_b,-hl_b],[y0mn-hw_b-0.1,y0mn-hw_b-0.3],[t0,t0],color='#8e44ad',lw=1.5)
ax_e.plot([s0+hl_b,s0+hl_b],[y0mn-hw_b-0.1,y0mn-hw_b-0.3],[t0,t0],color='#8e44ad',lw=1.5)
ax_e.text(s0/2,y0mn-hw_b-0.45,t0,r'$s_i(t)$',
          fontsize=FS_ANNOT,fontweight='bold',color='#8e44ad',ha='center',va='top')

# s_i(t+dt)
ax_e.plot([-hl_b,s1+hl_b],[y1mx+hw_b+0.2,y1mx+hw_b+0.2],[t1,t1],color='#8e44ad',lw=1.5,zorder=9)
ax_e.plot([-hl_b,-hl_b],[y1mx+hw_b+0.1,y1mx+hw_b+0.3],[t1,t1],color='#8e44ad',lw=1.5)
ax_e.plot([s1+hl_b,s1+hl_b],[y1mx+hw_b+0.1,y1mx+hw_b+0.3],[t1,t1],color='#8e44ad',lw=1.5)
ax_e.text(s1/2,y1mx+hw_b+0.45,t1,r'$s_i(t{+}\delta t)$',
          fontsize=FS_ANNOT,fontweight='bold',color='#8e44ad',ha='center',va='bottom')

# d_i(t)
ax_e.plot([s0+hl_b+0.2,s0+hl_b+0.2],[y0mn-hw_b,y0mx+hw_b],[t0,t0],color='#8e44ad',lw=1.5,zorder=9)
ax_e.plot([s0+hl_b+0.1,s0+hl_b+0.3],[y0mn-hw_b,y0mn-hw_b],[t0,t0],color='#8e44ad',lw=1.5)
ax_e.plot([s0+hl_b+0.1,s0+hl_b+0.3],[y0mx+hw_b,y0mx+hw_b],[t0,t0],color='#8e44ad',lw=1.5)
ax_e.text(s0+hl_b+0.5,(y0mn+y0mx)/2,t0,r'$d_i(t)$',
          fontsize=FS_ANNOT,fontweight='bold',color='#8e44ad',va='center')

# d_i(t+dt)
ax_e.plot([s1+hl_b+0.2,s1+hl_b+0.2],[y1mn-hw_b,y1mx+hw_b],[t1,t1],color='#8e44ad',lw=1.5,zorder=9)
ax_e.plot([s1+hl_b+0.1,s1+hl_b+0.3],[y1mn-hw_b,y1mn-hw_b],[t1,t1],color='#8e44ad',lw=1.5)
ax_e.plot([s1+hl_b+0.1,s1+hl_b+0.3],[y1mx+hw_b,y1mx+hw_b],[t1,t1],color='#8e44ad',lw=1.5)
ax_e.text(s1+hl_b+0.5,(y1mn+y1mx)/2,t1,r'$d_i(t{+}\delta t)$',
          fontsize=FS_ANNOT,fontweight='bold',color='#8e44ad',va='center')

# delta t
ax_e.plot([-hl_b-0.5,-hl_b-0.5],[y0mn-hw_b,y0mn-hw_b],[t0,t1],color='#555555',lw=1.5,zorder=9)
ax_e.plot([-hl_b-0.4,-hl_b-0.6],[y0mn-hw_b,y0mn-hw_b],[t0,t0],color='#555555',lw=1.5)
ax_e.plot([-hl_b-0.4,-hl_b-0.6],[y0mn-hw_b,y0mn-hw_b],[t1,t1],color='#555555',lw=1.5)
ax_e.text(-hl_b-0.8,y0mn-hw_b,(t0+t1)/2,r'$\delta t$',
          fontsize=FS_ANNOT,fontweight='bold',color='#555555',ha='center',va='center')

# volume label
ax_e.text(s0*0.5,(y0mn+y0mx)/2,t0,r'$|\mathcal{V}(t, C_i)|$',
          fontsize=FS_ANNOT,fontweight='bold',color='#8e44ad',ha='center',va='center',alpha=0.9)

ax_e.set_xlabel(r'Longitudinal $x$ (m)',fontsize=FS_LABEL,labelpad=10)
ax_e.set_ylabel(r'Lateral $y$ (m)',fontsize=FS_LABEL,labelpad=10)
ax_e.set_zlabel(r'Time $t$ (s)',fontsize=FS_LABEL,labelpad=10)
ax_e.set_xlim(-hl_b-1, s0+hl_b+1.5)
ax_e.set_ylim(y0mn-hw_b-0.8, y0mx+hw_b+0.8)
ax_e.set_zlim(t0-dt*0.8, t1+dt*0.5)
ax_e.set_xticks([0, s0])
ax_e.set_xticklabels(['$x_i$',r'$x_{L_i}(t)$'],fontsize=FS_TICK)
ax_e.set_yticks([y0mn-hw_b, y0mx+hw_b])
ax_e.set_yticklabels([r'$y_{\min}(t)$',r'$y_{\max}(t)$'],fontsize=FS_TICK)
ax_e.set_zticks([t0,t1])
ax_e.set_zticklabels([r'$t$',r'$t+\delta t$'],fontsize=FS_TICK)
ax_e.view_init(elev=22,azim=-55)
ax_e.grid(True,alpha=0.2)
ax_e.set_title('(e)',fontsize=FS_TITLE,fontweight='bold',pad=8)
leg_e=[
    mpatches.Patch(color='black',  label='Ego $i$'),
    mpatches.Patch(color='#c0392b',label='Virtual leader $L_i$'),
    mpatches.Patch(color='#24730a',label='Neighbours $N_1$, $N_2$'),
    mpatches.Patch(facecolor='#8e44ad',alpha=0.3,edgecolor='#8e44ad',
                   label=r'$|\mathcal{V}(t,C_i)|$'),
    Line2D([0],[0],color='k',lw=1.2,ls='-',marker='o',markersize=5,
           label='Cyclist trajectory'),
]
ax_e.legend(handles=leg_e,loc='upper center', fontsize=FS_LEGEND,
            framealpha=0.93,edgecolor='#cccccc',ncols=2)
#bbox_to_anchor=(-0.18,1.05)

fig.savefig('../figures/nbfd_full_viz.pdf', dpi=300, bbox_inches='tight')
fig.savefig('../figures/nbfd_full_viz.png', dpi=300, bbox_inches='tight')
print("Done.")