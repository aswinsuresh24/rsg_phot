'''
Asymmetric (2D RADMC-3D) amC model of the SN 2026sqf progenitor vs the 1D DUSTY amC wind + shell fit (asymmetric_fit.png).

Left: SED. The 1D amC wind + detached shell fit (grid twoshell_amC, as two_shell_fit.py): maximum-likelihood SED and the
16-84th percentile band of N_BAND posterior SEDs. The asymmetric model: the best RADMC-3D run of the L2 outflow + CE +
shell test (2026sqf_tmp/l2ce/radmc_l2ce.py, tag RUN): pure amC (Zubko ACAR, KMH), the r^-2 wind + gap + detached shell
radial profile of the best 1D sample inside R_ev (off-plane tau x 1.2, shell from 22 R_in), dust-free polar cavities
within THC of the axis, and an equatorial midplane 1 + C exp(-(cos theta / sin H_MID)^2) on the wind (angle-averaged wind
tau conserved), seen at INC from the pole; L refit (chi2_radmc on the same photometry, 5% floor). Residuals below.

Right: to-scale meridional cross-section of the dust the progenitor SED constrains: wind (R_in to y_shell / gap) shaded by
the model's latitude factor A(b) = 1 + C_MID exp(-(sin b / sin H_MID)^2) (opacity WIND_MAX A(b) / A(0); the radial r^-2
fall-off is not shown) and detached shell (to y_shell Y_shell, uniform in latitude, opacity SHELL_ALPHA), both absent in the
polar cavities |b| > 90 - THC; inset: the
inner 3e15 cm with the dust-free CE ejecta inside R_in (blue; required by the X-ray and Halpha gas, not by the SED).

python asymmetric_fit.py   (synphot env; needs the cached twoshell_amC posterior and the RADMC result in 2026sqf_tmp)
-> plots/asymmetric_fit.png
'''
import pickle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, Patch, Wedge

from single_shell_fit import FLOOR, HERE, MSUN, ROOT, chi2_radmc, fit, load_phot, ml_sed, model_sed

RUN = ROOT / '2026sqf_tmp/l2ce/runs/thc52_h20_c10_avg_tsc1.2_ys22/result.pkl'
INC = 75.                    # viewing angle from the pole (deg) of the asymmetric model shown
THC, H_MID, C_MID = 52., 20., 10.   # polar cavity half-opening, midplane half-thickness (deg) and contrast of RUN
Y_SHELL, GAP, YY_SHELL = 22., 1.2101, 1.6728       # RUN radial profile in units of R_in
C_1D, C_2D = '#FF5A5F', '#087E8B'                  # 1D amC (as two_shell_fit.py), 2D axisymmetric
C_DUST, C_CE = 'C2', '#3a6ea5'                     # cartoon: dust (as progenitor_cartoon.py), CE gas
N_BAND, BAND_ALPHA = 500, 0.25                     # posterior SEDs behind the 16-84th percentile band, its opacity
WIND_MAX, SHELL_ALPHA = 0.7, 0.55                  # cartoon opacity: wind at the equator, shell


def sed_band(n, q=(16, 84)):
    # q percentiles at each wavelength of the host-reddened SEDs of N_BAND seeded posterior draws of the fit n
    smp = n.results.samples_equal(rstate=np.random.default_rng(0))
    idx = np.random.default_rng(1).choice(len(smp), N_BAND, replace=False)
    return np.percentile([model_sed(n, th)[3] for th in smp[idx]], q, axis=0)


def asym_sed(n):
    # RADMC SED at INC (lam um, uJy, L refit, host-reddened as the DUSTY fits), its band fluxes and chi^2
    r = pickle.load(open(RUN, 'rb'))
    chi2, dlogl, m = r['chi2'][INC]
    lam, f = r['seds'][INC]
    return lam, f * 10**dlogl * n._rp.extinction_law(lam * 1e4, 3.1 * 0.02, 3.1), np.asarray(m), chi2, r['RIN']


def dust_masses():
    # dust masses (Msun) of the wind and the shell of RUN, integrated over its axisymmetric (r, theta) grid
    r = pickle.load(open(RUN, 'rb'))
    dV = 2 * np.pi / 3 * np.diff(r['ri']**3)[:, None] * np.diff(-np.cos(r['th']))[None, :]
    return (r['rho_w'] * dV).sum() / MSUN, (r['rho_sh'] * dV).sum() / MSUN


def sci(x, d=1):
    # x as LaTeX m x 10^e
    e = int(np.floor(np.log10(x)))
    return f'{x / 10**e:.{d}f}\\times10^{{{e}}}'


def latitude_factor(b):
    # RUN's equatorial enhancement of the wind at latitude b (deg), relative to the equator
    f = lambda x: 1 + C_MID * np.exp(-(np.sin(np.radians(x)) / np.sin(np.radians(H_MID)))**2)
    return f(b) / f(0.)


def shade(ax, r0, r1, level, zorder):
    # fill r0..r1 at latitudes |b| < 90 - THC on both sides of the axis, opacity level(b) (C_DUST, transparent at 0)
    cmap = LinearSegmentedColormap.from_list('', [(*to_rgb(C_DUST), 0.), (*to_rgb(C_DUST), 1.)])
    b = np.linspace(-(90 - THC), 90 - THC, 241)
    R, B = np.meshgrid([r0, r1], np.radians(b), indexing='ij')
    for sgn in (1, -1):
        ax.pcolormesh(sgn * R * np.cos(B), R * np.sin(B), np.broadcast_to(level(b), R.shape), cmap=cmap, vmin=0, vmax=1,
                      shading='gouraud', rasterized=True, zorder=zorder)


def dust(ax, r_in, r_w, r_s0, r_s1, outer=True):
    # wind shaded by the latitude factor; shell (if outer) uniform in latitude
    shade(ax, r_in, r_w, lambda b: WIND_MAX * latitude_factor(b), 3)
    if outer:                                           # uniform: plain wedges (no mesh seams)
        for c in (0, 180):
            ax.add_patch(Wedge((0, 0), r_s1, c - (90 - THC), c + (90 - THC), width=r_s1 - r_s0, fc=C_DUST, ec='none',
                               alpha=SHELL_ALPHA, zorder=4))


def binary(ax, dx, ms):
    # schematic AGB star (red) + white dwarf (small, white) at +-dx about the centre (separation not to scale)
    ax.plot(-dx, 0, 'o', color='firebrick', ms=ms, mec='k', mew=0.5, zorder=11)
    ax.plot(dx, 0, 'o', color='white', ms=0.55 * ms, mec='k', mew=0.6, zorder=11)


def observer(ax, L, fs):
    # arrow along INC to radius L, then an eye '<)' looking back at the source: lids meeting beyond the arrow tip,
    # open (no cornea line) towards the source, with an arc centred on the lid vertex
    a = np.radians(INC)
    u = np.array([np.sin(a), np.cos(a)])                 # outward along the sightline
    p = np.array([-u[1], u[0]])
    ax.annotate('', xy=L * u, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='k', lw=1.2), zorder=8)
    size, half = 0.5, np.radians(28)
    v = (L + 0.1 + size) * u                             # lid vertex
    ends = [v - size * (np.cos(half) * u + s * np.sin(half) * p) for s in (1, -1)]
    for e in ends:
        ax.plot(*zip(v, e), color='k', lw=1.3, zorder=8, solid_capstyle='round')
    t = np.linspace(-half, half, 30)
    iris = v[:, None] - 0.55 * size * (np.cos(t) * u[:, None] + np.sin(t) * p[:, None])   # arc centred on the lid vertex
    ax.plot(*iris, color="k", lw=1.2, zorder=8)
    tip = L * u
    ax.text(tip[0] - 0.3, tip[1] + 0.12, 'to observer', fontsize=fs, ha='right', va='bottom', zorder=8)


def main():
    labelfontsize, tickfontsize, legendfontsize = 15, 14, 12
    phot = load_phot(instruments=['NIRCam', 'MIRI'], name='')
    det, ul = ~phot['uplim'], phot['uplim']
    sig = np.hypot(phot['fluxerr'], FLOOR * phot['flux'])

    n = fit('twoshell_amC', phot)
    _, m1, lam1, sed1 = ml_sed(n)
    band1, chi1 = sed_band(n), chi2_radmc(n.phot, m1)
    lam2, sed2, m2, chi2, r_in = asym_sed(n)
    print(f'1D amC wind + shell ML chi2 {chi1:.2f}; asymmetric (i {INC:g}) chi2 {chi2:.2f}, check {chi2_radmc(n.phot, m2):.2f}')

    fig = plt.figure(figsize=(13, 4.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], width_ratios=[1, 0.99], hspace=0.09, wspace=0.2)
    ax, rx, cx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

    # --- SED (style of two_shell_fit.plot_fit)
    rx.sharex(ax)
    ax.errorbar(phot['wave'][det], phot['flux'][det], yerr=[phot['err_lo'][det], phot['err_hi'][det]],
                fmt='o', mfc='royalblue', mec='black', ms=6, zorder=5)
    ax.errorbar(phot['wave'][ul], phot['flux'][ul], yerr=0.3 * phot['flux'][ul], uplims=True,
                fmt='_', color='royalblue', ms=8, zorder=5, alpha=0.8)
    ax.fill_between(lam1, *band1, color=C_1D, alpha=BAND_ALPHA, lw=0, zorder=1)
    ax.plot(lam1, sed1, color=C_1D, lw=1.8, zorder=3)
    k = (lam2 > 0.9) & (lam2 < 32)
    ax.plot(lam2[k], sed2[k], color=C_2D, lw=1.8, zorder=4)
    for m, c in ((m1, C_1D), (m2, C_2D)):
        rx.plot(phot['wave'][det], ((phot['flux'] - m) / sig)[det], 'o-', color=c, ms=4)
    hs = [plt.Line2D([], [], ls='none', marker='o', mfc='royalblue', mec='black', ms=6),
          (Patch(color=C_1D, alpha=BAND_ALPHA, lw=0), plt.Line2D([], [], color=C_1D, lw=1.8)),
          plt.Line2D([], [], color=C_2D, lw=1.8)]
    lbs = ['NIRCam + MIRI photometry', f'amC wind + shell (1D), $\\chi^2$ = {chi1:.1f}',
           f'2D axisymmetric, $i$ = {INC:g}$^\\circ$, $\\chi^2$ = {chi2:.1f}']
    ax.legend(hs, lbs, fontsize=legendfontsize, loc='upper left', labelspacing=0.3, framealpha=0.9)
    rx.axhline(0, color='k', lw=0.8)
    for y in (-1, 1):
        rx.axhline(y, color='grey', ls='--', lw=0.8, alpha=0.5, zorder=0)
    ax.set(xscale='log', yscale='log', xlim=(1.0, 30), ylim=(0.05, 1000))
    rx.set(ylim=(-3, 3))
    ax.tick_params(labelbottom=False)
    ax.set_ylabel(r'$F_\nu$ ($\mu$Jy)', fontsize=labelfontsize)
    rx.set_ylabel(r'$\Delta / \sigma$', fontsize=labelfontsize)
    rx.set_xlabel(r'$\lambda$ ($\mu$m)', fontsize=labelfontsize)
    fig.align_ylabels([ax, rx])

    # --- cartoon (units 1e16 cm), radii to scale; the inner zoom sits to the right of the dust
    U, ZLIM = 1e16, 4.23
    r_w, r_s0, r_s1 = r_in * Y_SHELL / GAP / U, r_in * Y_SHELL / U, r_in * Y_SHELL * YY_SHELL / U
    m_w, m_s = dust_masses()
    print(f'dust masses: wind {m_w:.2e}, shell {m_s:.2e} Msun; outer radii wind {r_w * U:.2e}, shell {r_s1 * U:.2e} cm')
    dust(cx, r_in / U, r_w, r_s0, r_s1)
    binary(cx, 0.13, 7)
    observer(cx, 4.35, legendfontsize)
    cx.text(-0.5 * (r_s0 + r_s1), 0.45, 'shell', ha='center', va='bottom', fontsize=legendfontsize, zorder=8)
    cx.text(-0.55 * r_w, 0.45, 'wind', ha='center', va='bottom', fontsize=legendfontsize, zorder=8)
    cx.text(0, 2.35, 'polar cavity', ha='center', va='center', fontsize=legendfontsize, color='grey')
    # dust mass and outer radius of each component, boxed in the polar cavities with a leader to the component
    box = dict(boxstyle='round,pad=0.3', fc='white', ec='0.45', lw=0.8)
    for txt, xy, xyt, va in ((f'$M_d = {sci(m_s)}\\,M_\\odot$\n$R_{{\\rm out}} = {sci(r_s1 * U)}$ cm',
                              (-0.5 * (r_s0 + r_s1) * np.cos(np.radians(28)), 0.5 * (r_s0 + r_s1) * np.sin(np.radians(28))),
                              (-2.3, 2.85), 'bottom'),
                             (f'$M_d = {sci(m_w)}\\,M_\\odot$\n$R_{{\\rm out}} = {sci(r_w * U)}$ cm',
                              (-0.6 * r_w * np.cos(np.radians(22)), -0.6 * r_w * np.sin(np.radians(22))),
                              (0, -1.85), 'top')):
        cx.annotate(txt, xy=xy, xytext=xyt, ha='center', va=va, fontsize=legendfontsize - 2, bbox=box, zorder=12,
                    arrowprops=dict(arrowstyle='-', color='0.45', lw=0.8, shrinkA=0, shrinkB=2))
    cx.set_aspect('equal')
    cx.set(xlim=(-4.6, 6.6), ylim=(-ZLIM, ZLIM))
    cx.set_xlabel(r'$x$ ($10^{16}$ cm)', fontsize=labelfontsize)
    cx.set_ylabel(r'$z$ ($10^{16}$ cm)', fontsize=labelfontsize)

    # inset (lower right, over the edge of the shell): inner 3e15 cm (units 1e15 cm), CE ejecta inside R_in
    V, Z = 1e15, 3.
    bx, by, bw = 3.75, -ZLIM + 0.15, 2.7                      # inset corner and side (cartoon units)
    ix = cx.inset_axes([bx, by, bw, bw], transform=cx.transData)
    dust(ix, r_in / V, 10, 0, 0, outer=False)
    ix.add_patch(Circle((0, 0), r_in / V, fc=C_CE, ec='none', alpha=0.25, zorder=5))
    ix.add_patch(Circle((0, 0), r_in / V, fc='none', ec=C_CE, ls='--', lw=1.2, zorder=6))
    binary(ix, 0.35, 8)
    ix.text(0, 1.2 * r_in / V, 'CE gas', color=C_CE, ha='center', va='bottom', fontsize=legendfontsize - 2, zorder=8)
    ix.plot([-0.5, 0.5], [-2.0, -2.0], color='k', lw=1.5, zorder=8)                 # scale bar
    ix.text(0, -2.15, r'$10^{15}$ cm', ha='center', va='top', fontsize=tickfontsize - 6, zorder=8)
    ix.set_aspect('equal')
    ix.set(xlim=(-Z, Z), ylim=(-Z, Z), xticks=[], yticks=[])
    ix.tick_params(axis='both', which='both', length=0)
    # zoom marker: the inset's field at the centre of the cartoon, joined to the inset's left corners
    z = Z * V / U
    cx.add_patch(plt.Rectangle((-z, -z), 2 * z, 2 * z, fc='none', ec='grey', lw=0.8, zorder=10))
    for zc, zi in ((z, by + bw), (-z, by)):
        cx.plot((z, bx), (zc, zi), color='grey', lw=0.8, zorder=10)

    for a in (ax, rx, cx):
        a.tick_params(axis='both', which='both', labelsize=tickfontsize)
    fig.savefig(HERE / 'asymmetric_fit.png', bbox_inches='tight', dpi=400)


if __name__ == '__main__':
    main()
