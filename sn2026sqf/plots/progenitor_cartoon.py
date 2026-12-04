'''
Cartoon of the SN 2026sqf progenitor CSM (meridional cross-section, radii to scale): the amC wind + detached shell, all inside
the SN destruction radius R_ev, and the start of a detached equatorial torus beyond R_ev (qualitative opening angles).

The minimal Na I D absorption needs the SN to clear every sightline, so all spherical dust must lie inside R_ev; dust beyond
R_ev can exist only out of the line of sight, i.e. equatorially. Geometry: the best twoshell_amC posterior sample (paper
table) whose shell ends inside R_ev (chi2 4.8; RADMC-3D 4.35, with or without a torus beyond R_ev):
R_in = 1.11e15 cm, wind to y_shell / gap, shell from y_shell to y_shell * Y_shell (y = r / R_in). R_ev = 8.42e16 cm: amC
evaporation (1800 K) at the SN peak (L_peak 3e43 erg/s, 30 d rise, T_peak 8000 K).

python progenitor_cartoon.py   -> sn2026sqf_progenitor_cartoon.png
'''
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Wedge

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from obs import ROOT

plt.style.use(ROOT / 'jwstrsg.mplstyle')

U = 1e17                                                   # plot unit (cm)
R_IN, Y_SHELL, GAP, YY_SHELL = 1.1123e15, 31.874, 1.2101, 1.6728
R_EV = 8.42e16 / U
R_WIND = R_IN * Y_SHELL / GAP / U                          # wind: R_in .. y_shell / gap
R_SH0, R_SH1 = R_IN * Y_SHELL / U, R_IN * Y_SHELL * YY_SHELL / U
TH_TORUS = (6, 8)                                          # half-openings (deg) of the two torus shades (qualitative)
R_TORUS = 2.0                                              # drawn past the frame: only its beginning is shown
INC = 20                                                   # example sightline (deg from the pole)


def torus(ax, th, **kw):
    for c in (0, 180):
        ax.add_patch(Wedge((0, 0), R_TORUS, c - th, c + th, width=R_TORUS - R_EV, **kw))


def main():
    labelfontsize, tickfontsize, fs = 15, 14, 12
    fig, ax = plt.subplots(figsize=(6, 4.2))
    torus(ax, TH_TORUS[1], fc='C2', ec='none', alpha=0.25, zorder=2)
    torus(ax, TH_TORUS[0], fc='C2', ec='none', alpha=0.45, zorder=3)
    ax.add_patch(Circle((0, 0), R_EV, fc='none', ec='k', ls='--', lw=1.0, zorder=5))
    ax.add_patch(Circle((0, 0), R_SH1, fc='C2', ec='none', alpha=0.55, zorder=6))
    ax.add_patch(Circle((0, 0), R_SH0, fc='white', ec='none', zorder=6))
    ax.add_patch(Circle((0, 0), R_WIND, fc='C2', ec='none', alpha=0.25, zorder=7))
    ax.plot(0, 0, '*', color='firebrick', ms=11, mec='k', mew=0.5, zorder=9)
    a, L = np.radians(INC), 1.1
    ax.annotate('', xy=(L * np.sin(a), L * np.cos(a)), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color='k', lw=1.2), zorder=8)
    ax.text(L * np.sin(a) + 0.06, L * np.cos(a) - 0.04, 'to observer', fontsize=fs, va='top')
    ax.text(R_EV * np.cos(np.radians(135)) - 0.04, R_EV * np.sin(np.radians(135)) + 0.03, r'$R_{\rm ev}$',
            ha='right', fontsize=fs + 1, zorder=8)
    ax.text(0, -R_EV - 0.06, 'wind + shell', ha='center', va='top', fontsize=fs, zorder=8)
    ax.text(1.2, 0.2, 'torus', ha='center', va='bottom', fontsize=fs, zorder=8)
    ax.set_aspect('equal')
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.2, 1.25))
    ax.set_xlabel(r'$x$ ($10^{17}$ cm)', fontsize=labelfontsize)
    ax.set_ylabel(r'$z$ ($10^{17}$ cm)', fontsize=labelfontsize)
    ax.tick_params(axis='both', which='both', labelsize=tickfontsize)
    fig.savefig(HERE / 'sn2026sqf_progenitor_cartoon.png', bbox_inches='tight', dpi=400)


if __name__ == '__main__':
    main()
