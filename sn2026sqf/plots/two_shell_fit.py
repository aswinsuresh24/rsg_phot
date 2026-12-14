'''
DUSTY wind + detached shell fits to the SN 2026sqf progenitor SED with the silicate (Sil-Ow + 15% corundum, MARCS) and
amC (pure amC, MARCS; grid twoshell_amC) grids (dust_twoshell.py: r^-2 wind of optical-depth fraction f_wind out to
y_shell / gap, then a shell from y_shell to y_shell Y_shell, in units of R_in; silicate T_in fixed at 790 K).

Fit settings, caching and plotting as single_shell_fit.py (fit and the SED functions are imported from it). The fit figure
(shell_fits.png) has the single-shell fits of single_shell_fit.py (left, cached posteriors) and the wind + shell fits
(right): each fit's maximum-likelihood SED and the 16-84th percentile band of N_BAND posterior SEDs at each wavelength,
with residuals of the maximum likelihood.

Structure figure (two_shell_structure.png): dust density of the silicate (left) and amC (right) fits, N_STRUCT
equal-weight posterior draws shaded by their chi^2 (darker = lower; one chi^2 scale for both panels) and the maximum
likelihood (thick), with the density of steady winds of constant dust mass-loss rate at V_WIND (grey dashed) and the
lookback time r / V_WIND on the top axis.
rho_d = tau_V eta(y) / (kappa_V R_in), eta the tabulated wind + gap + shell profile DUSTY reads
(dust_twoshell.windshell_density_profile, normalised to int eta dy = 1), R_in interpolated on the fit's grid and scaled
as sqrt(L) (as dust_mass.py). kappa_V: single_shell_fit.kappa_v, the Mie extinction of the fit's KMH mix (silicate or
pure amC) at 0.55 um per gram of dust.

python two_shell_fit.py [--rerun]   (synphot env)  -> printed fits, plots/shell_fits.png, plots/two_shell_structure.png
'''
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Patch

from single_shell_fit import GRIDS as SINGLE
from single_shell_fit import (FLOOR, HERE, MSUN, NK_CARBON, V_WIND, YR, chi2_radmc, fit, kappa_v, load_phot, mdot_lines,
                              ml_sed, model_sed)
from rsg_phot.dust_twoshell import windshell_density_profile

# name: (grid, label, colour, n,k mix for kappa_V (None = silicate), structure legend placement clear of the draws)
GRIDS = {'silicate': ('twoshell_SilOw_cor15', r'Sil-Ow + $15\%\,$Al$_2$O$_3$', '#20A4F3', None, dict(loc='lower right')),
         'carbon': ('twoshell_amC', 'amC', '#FF5A5F', NK_CARBON, dict(loc='upper right', bbox_to_anchor=(1, 0.88)))}
GEO = ('f_wind', 'y_shell', 'gap', 'Y_shell')
N_BAND = 500                 # posterior SEDs behind the 16-84th percentile band of the fit plot
BAND_ALPHA = 0.25            # opacity of that band
N_STRUCT = 100               # posterior draws per structure panel
DRAW_ALPHA = 0.3             # opacity of the structure posterior draws
LABEL_POS = {'silicate': (0.97, 'right'), 'carbon': (0.03, 'left')}   # composition label: x (axes) and alignment, near the top
CHI2_HI = 84                 # percentile of the pooled draw chi^2 at the pale end of the structure colour scale


def sed_band(n, q=(16, 84)):
    # q percentiles at each wavelength of the host-reddened SEDs of N_BAND seeded posterior draws of the fit n
    smp = n.results.samples_equal(rstate=np.random.default_rng(0))
    idx = np.random.default_rng(1).choice(len(smp), N_BAND, replace=False)
    return np.percentile([model_sed(n, th)[3] for th in smp[idx]], q, axis=0)


def fit_summary(n, label, c):
    # what plot_fit draws for the fit n: label, colour, ML band fluxes, lam, ML SED, 16-84th percentile band, ML chi^2
    _, m, lam, sed = ml_sed(n)
    return label, c, m, lam, sed, sed_band(n), chi2_radmc(n.phot, m)


def density_draws(n, kappa):
    # maximum likelihood (first) and N_STRUCT seeded posterior draws of the wind + shell fit n: profiles {r, rho} and chi^2
    smp = n.results.samples_equal(rstate=np.random.default_rng(0))
    idx = np.random.default_rng(1).choice(len(smp), N_STRUCT, replace=False)
    thetas = np.vstack([n.results.samples[np.argmax(n.results.logl)], smp[idx]])
    p = {**n.fixed, **dict(zip(n.model_fit_params, thetas.T))}
    p = {k: np.broadcast_to(v, len(thetas)) for k, v in p.items()}
    R_in = n.model.r_in(p['luminosity'], *(p[n.GRID_NAMES.get(k, k)] for k in n.model.AXES))
    prof, chi2 = [], []
    for j, th in enumerate(thetas):
        y, eta, _ = windshell_density_profile(*(p[k][j] for k in GEO))
        eta = eta / np.trapezoid(eta, y)
        prof.append(dict(r=y * R_in[j], rho=p['tau_V'][j] * eta / (kappa * R_in[j])))
        chi2.append(chi2_radmc(n.phot, n.model_flux(th)))
    return prof, np.array(chi2)


def shade(c, pale=0.9):
    # colour map from c (low chi^2) to c blended a fraction pale toward white (high chi^2)
    c = np.array(to_rgb(c))
    return LinearSegmentedColormap.from_list('', [c, c + pale * (1 - c)])


def dark(c, f=0.35):
    # c blended a fraction f toward black (the maximum-likelihood line)
    return tuple((1 - f) * np.array(to_rgb(c)))


def plot_fit(phot, panels, fname, labelfontsize=15, tickfontsize=14, legendfontsize=12):
    # one column per geometry, panels {title: [fit_summary, ...]}: SED with each fit's maximum likelihood and 16-84th
    # percentile band (top), residuals of the maximum likelihood in sigma (bottom); y axes shared along each row
    det, ul = ~phot['uplim'], phot['uplim']
    sig = np.hypot(phot['fluxerr'], FLOOR * phot['flux'])
    fig, axes = plt.subplots(2, len(panels), sharex=True, sharey='row', figsize=(12, 5), squeeze=False,
                             gridspec_kw={'height_ratios': [3, 1], 'wspace': 0.02, 'hspace': 0.09})
    for i, ((title, fits), ax, rx) in enumerate(zip(panels.items(), *axes)):
        ax.errorbar(phot['wave'][det], phot['flux'][det], yerr=[phot['err_lo'][det], phot['err_hi'][det]],
                    fmt='o', mfc='royalblue', mec='black', ms=6, zorder=5)
        ax.errorbar(phot['wave'][ul], phot['flux'][ul], yerr=0.3 * phot['flux'][ul], uplims=True,
                    fmt='_', color='royalblue', ms=8, zorder=5, alpha=0.8)
        # legend: each fit as its band with the maximum-likelihood line drawn over it; the photometry in the first panel
        hs, lbs = [], []
        if i == 0:
            hs.append(plt.Line2D([], [], ls='none', marker='o', mfc='royalblue', mec='black', ms=6))
            lbs.append('NIRCam + MIRI photometry')
        for label, c, m, lam, sed, band, chi2 in fits:
            ax.fill_between(lam, *band, color=c, alpha=BAND_ALPHA, lw=0, zorder=1)
            ax.plot(lam, sed, color=c, lw=1.8, zorder=3)
            rx.plot(phot['wave'][det], ((phot['flux'] - m) / sig)[det], 'o-', color=c, ms=4)
            hs.append((Patch(color=c, alpha=BAND_ALPHA, lw=0), plt.Line2D([], [], color=c, lw=1.8)))
            lbs.append(f'{label}, $\\chi^2$ = {chi2:.1f}')
        ax.legend(hs, lbs, fontsize=legendfontsize, loc='upper left', labelspacing=0.3, framealpha=0.9)
        ax.text(0.97, 0.05, title, transform=ax.transAxes, ha='right', va='bottom', fontsize=labelfontsize)
        rx.axhline(0, color='k', lw=0.8)
        for y in (-1, 1):                                   # guides at 1 sigma
            rx.axhline(y, color='grey', ls='--', lw=0.8, alpha=0.5, zorder=0)
    axes[0, 0].set(xscale='log', yscale='log', xlim=(1.0, 30), ylim=(0.05, 200))
    axes[1, 0].set(ylim=(-3, 3))
    # 1 sigma label at the left end of the first residual panel, just above the line; font size = the spacing
    # between the 0 and 1 sigma lines in points (~ the 1-to-3 sigma spacing of bb_fit.png, so the labels match)
    y0, y1 = axes[1, 0].get_ylim()
    fs = axes[1, 0].get_position().height * fig.get_figheight() * 72 / (y1 - y0)
    axes[1, 0].text(0.015, 1.1, r'$1\sigma$', transform=axes[1, 0].get_yaxis_transform(), ha='left', va='bottom',
                    color='grey', fontsize=fs)
    axes[0, 0].set_ylabel(r'$F_\nu$ ($\mu$Jy)', fontsize=labelfontsize)
    axes[1, 0].set_ylabel(r'$\Delta / \sigma$', fontsize=labelfontsize)
    fig.align_ylabels(axes[:, 0])
    for a in axes.flat:
        a.tick_params(axis='both', which='both', labelsize=tickfontsize)
    # one x label centred below the panels, just outside the drawn tick labels
    fig.canvas.draw()
    ybot = min(a.xaxis.get_tightbbox(fig.canvas.get_renderer()).y0 for a in axes[1]) - 4 * fig.dpi / 72
    fig.text((axes[1, 0].get_position().x0 + axes[1, -1].get_position().x1) / 2,
             fig.transFigure.inverted().transform((0, ybot))[1], r'$\lambda$ ($\mu$m)', ha='center', va='top',
             fontsize=labelfontsize)
    fig.savefig(fname, bbox_inches='tight', dpi=400)


def plot_structure(res, fname, labelfontsize=15, tickfontsize=14, legendfontsize=12):
    # rho_d(r) of each fit, res {name: (profiles, chi2)} from density_draws: draws shaded by chi^2 on one scale,
    # maximum likelihood thick, grey dashed steady winds at V_WIND
    pooled = np.concatenate([chi2[1:] for _, chi2 in res.values()])
    norm = Normalize(pooled.min(), np.percentile(pooled, CHI2_HI))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True, gridspec_kw={'wspace': 0.02})
    for a, (name, (grid, label, c, nk, leg)) in zip(axes, GRIDS.items()):
        prof, chi2 = res[name]
        cmap = shade(c)
        for j in np.argsort(chi2[1:])[::-1] + 1:           # high chi^2 first, so the best draws lie on top
            a.plot(prof[j]['r'], prof[j]['rho'], color=cmap(norm(chi2[j])), lw=0.6, alpha=DRAW_ALPHA, zorder=2)
        a.plot(prof[0]['r'], prof[0]['rho'], color=dark(c), lw=2, zorder=5,
               path_effects=[patheffects.withStroke(linewidth=3, foreground='white')])
        handles = [plt.Line2D([], [], color=dark(c), lw=2, label=f'max. likelihood, $\\chi^2$ = {chi2[0]:.1f}'),
                   plt.Line2D([], [], color=cmap(0.3), lw=1, alpha=DRAW_ALPHA, label='posterior draws')]
        if a is axes[0]:
            handles.append(plt.Line2D([], [], color='grey', ls='--', lw=0.8, alpha=0.6,
                                      label=rf'$\dot{{M}}_d$ ($M_\odot$ yr$^{{-1}}$), $v_w$ = {V_WIND:g} km s$^{{-1}}$'))
        a.legend(handles=handles, fontsize=legendfontsize, framealpha=0.9, **leg)
        x, ha = LABEL_POS[name]
        a.text(x, 0.89, label, transform=a.transAxes, ha=ha, va='top', fontsize=labelfontsize, color=c, zorder=7,
               bbox=dict(fc='white', ec='none', alpha=0.7, pad=0.5))      # below the mass-loss labels on the top edge
    # common limits: from just inside the smallest R_in to just outside the largest outer radius, and from just below
    # the lowest maximum-likelihood gap floor (amC; deeper draw gaps run off the bottom) to above the highest draw
    every = [o for prof, _ in res.values() for o in prof]
    axes[0].set(xscale='log', yscale='log', xlim=(min(o['r'][0] for o in every) / 2, 2 * max(o['r'][-1] for o in every)),
                ylim=(min(prof[0]['rho'].min() for prof, _ in res.values()) / 2, 3 * max(o['rho'].max() for o in every)))
    v = V_WIND * 1e5 * YR                                   # cm per yr: top axis, lookback time r / V_WIND
    secs = []
    for a in axes:
        mdot_lines(a)
        a.tick_params(axis='both', which='both', labelsize=tickfontsize)
        a.tick_params(axis='x', which='both', top=False)
        secs.append(a.secondary_xaxis('top', functions=(lambda r: r / v, lambda t: t * v)))
        secs[-1].tick_params(axis='x', which='both', labelsize=tickfontsize)
    axes[0].set_ylabel(r'$\rho_d$ (g cm$^{-3}$)', fontsize=labelfontsize)
    # one x label below and one above both panels, centred on the pair, just outside the drawn tick labels
    fig.canvas.draw()
    rend, inv, pad = fig.canvas.get_renderer(), fig.transFigure.inverted(), 6 * fig.dpi / 72
    xc = (axes[0].get_position().x0 + axes[1].get_position().x1) / 2
    ybot = inv.transform((0, min(a.xaxis.get_tightbbox(rend).y0 for a in axes) - pad))[1]
    ytop = inv.transform((0, max(sx.get_tightbbox(rend).y1 for sx in secs) + pad))[1]
    fig.text(xc, ybot, 'r (cm)', ha='center', va='top', fontsize=labelfontsize)
    fig.text(xc, ytop, f'lookback time at $v_w$ = {V_WIND:g} km s$^{{-1}}$ (yr)', ha='center', va='bottom',
             fontsize=labelfontsize)
    fig.savefig(fname, bbox_inches='tight', dpi=400)


def main():
    rerun = '--rerun' in sys.argv
    phot = load_phot(instruments=['NIRCam', 'MIRI'], name=f'')

    fits, res = [], {}
    for name, (grid, label, c, nk, leg) in GRIDS.items():
        n = fit(grid, phot, rerun)
        p, m, lam, sed = ml_sed(n)
        smp = n.results.samples_equal(rstate=np.random.default_rng(0))     # seeded: reproducible draws
        print(f'\n{name} wind + shell ({grid}): log Z {n.results.logz[-1]:.2f}, ML chi2 {chi2_radmc(n.phot, m):.1f}')
        print('    ML: ' + ', '.join(f'{k} {v:.4g}' for k, v in p.items()))
        print('    16/50/84: ' + '; '.join(f'{k} ' + '/'.join(f'{q:.4g}' for q in np.percentile(smp[:, i], [16, 50, 84]))
                                          for i, k in enumerate(n.model_fit_params)))
        fits.append(fit_summary(n, label, c))
        res[name] = density_draws(n, kappa_v(nk=nk))
        chi2 = res[name][1]
        print(f'    structure draws chi2 min/16/50/84/max '
              + '/'.join(f'{q:.1f}' for q in np.percentile(chi2[1:], [0, 16, 50, 84, 100])))

    legendfontsize = 12
    tickfontsize = 14
    labelfontsize = 15
    single = [fit_summary(fit(SINGLE[k][0], phot), *SINGLE[k][1:]) for k in GRIDS]     # cached single-shell posteriors
    plot_fit(phot, {'Single shell': single, 'Wind + shell': fits}, HERE / 'shell_fits.png', labelfontsize, tickfontsize,
             legendfontsize)
    plot_structure(res, HERE / 'two_shell_structure.png', labelfontsize, tickfontsize, legendfontsize)


if __name__ == '__main__':
    main()
