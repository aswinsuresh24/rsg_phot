'''
DUSTY wind + detached shell fit to the SN 2026sqf progenitor SED with the silicate grid (Sil-Ow + 15% corundum,
MARCS; dust_twoshell.py: r^-2 wind of optical-depth fraction f_wind out to y_shell / gap, then a shell from y_shell to
y_shell Y_shell, in units of R_in; T_in fixed at 790 K), compared with the silicate single shell.

Fit settings, caching and plotting as single_shell_fit.py (fit and the SED functions are imported from it), so the
single-shell posterior is the same cached file. The plot shows N_DRAW random posterior samples of the wind + shell fit
with its maximum-likelihood SED, and the single-shell maximum-likelihood SED for comparison.

Structure figure (two_shell_structure.png), at the maximum likelihood (thick) and the same N_DRAW posterior draws (thin):
dust temperature from DUSTY radial profiles (one DUSTY run per sample with the radial table, cached in sn2026sqf/data),
dust density rho_d = tau_V eta(y) / (kappa_V R_in) with eta the tabulated wind + gap + shell profile DUSTY reads
(dust_twoshell.windshell_density_profile, normalised to int eta dy = 1) and R_in = r1 sqrt(L / 1e4 Lsun), the dust
mass-loss history 4 pi r^2 rho_d v at lookback r / v for a constant V_WIND, and a slice through the maximum-likelihood
density. kappa_V: Mie extinction of the KMH silicate mix at 0.55 um per gram of dust.

python two_shell_fit.py [--rerun]   (synphot env)  -> printed fits, plots/two_shell_fit.png, plots/two_shell_structure.png
'''
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from single_shell_fit import (CACHE, FLOOR, HERE, MSUN, N_DRAW, V_WIND, YR, cached_radial, chi2_radmc, fit,
                              kappa_v, load_phot, ml_sed, model_sed, run_radial)

# name: (grid, label, colour, line style)
GRIDS = {'two shell': ('twoshell_SilOw_cor15', 'Silicate wind + shell', 'C0', '-'),
         'single shell': ('shell_SilOw_cor15', 'Silicate single shell', 'C3', '--')}
GEO = ('f_wind', 'y_shell', 'gap', 'Y_shell')


def radial(task):
    # silicate wind + shell (Teff, T_in, tau_V, f_wind, y_shell, gap, Y_shell): run_radial
    from rsg_phot.dust_twoshell import twoshell_likelihood
    teff, tin, tau, fw, ys, g, Ys = task
    return run_radial(twoshell_likelihood, {'temp': teff, 'dust_temp': tin, 'tau': tau, 'f_wind': fw, 'y_shell': ys,
                                            'gap': g, 'Y_shell': Ys})


def structure(n, thetas, rerun=False):
    # radius (cm), dust density (g cm^-3) and T_d (K) at each sample in thetas
    from rsg_phot.dust_twoshell import windshell_density_profile
    col = {k: i for i, k in enumerate(n.model_fit_params)}
    teff, tin = n.model.meta['temp'], n.fixed['dust_temp']
    tasks = [(teff, tin) + tuple(float(th[col[k]]) for k in ('tau_V',) + GEO) for th in thetas]
    prof = cached_radial(CACHE / 'two_shell_radial.pkl', radial, tasks, rerun)
    kap, out = kappa_v(), []
    for (r1, yd, td), th in zip(prof, thetas):
        ri = r1 * np.sqrt(10**(th[col['luminosity']] - 4))
        y, eta, _ = windshell_density_profile(*(th[col[k]] for k in GEO))
        eta = eta / np.trapezoid(eta, y)
        out.append(dict(r=y * ri, rho=th[col['tau_V']] * eta / (kap * ri),
                        td=10**np.interp(np.log10(y), np.log10(yd), np.log10(td))))
    return out


def plot_structure(prof, fname, labelfontsize=15, tickfontsize=14, legendfontsize=12):
    # T_d(r), rho_d(r), dust mass-loss history at V_WIND (maximum likelihood thick, draws thin) and an ML density slice
    fig, ((aT, aR), (aM, aS)) = plt.subplots(2, 2, figsize=(10, 8), gridspec_kw={'hspace': 0.2, 'wspace': 0.32})
    v = V_WIND * 1e5
    for j, o in enumerate(prof):
        kw = dict(color='C0', lw=2, zorder=5) if j == 0 else dict(color='C1', lw=0.5, alpha=0.25, zorder=2)
        aT.plot(o['r'], o['td'], **kw)
        aR.plot(o['r'], o['rho'], **kw)
        aM.plot(o['r'] / v / YR, 4 * np.pi * o['r']**2 * o['rho'] * v * YR / MSUN, **kw)
    for a, xl, yl in ((aT, 'r (cm)', r'$T_d$ (K)'), (aR, 'r (cm)', r'$\rho_d$ (g cm$^{-3}$)'),
                      (aM, f'lookback time at {V_WIND:g} km s$^{{-1}}$ (yr)', r'$\dot{M}_d$ (M$_\odot$ yr$^{-1}$)')):
        a.set(xscale='log', yscale='log')
        a.set_xlabel(xl, fontsize=labelfontsize)
        a.set_ylabel(yl, fontsize=labelfontsize)
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    aT.set_yticks([100, 200, 400, 800])
    aT.yaxis.set_major_formatter(ScalarFormatter())
    aT.yaxis.set_minor_formatter(NullFormatter())
    aR.set_ylim(prof[0]['rho'].min() / 3, None)
    aM.set_ylim(4 * np.pi * (prof[0]['r']**2 * prof[0]['rho']).min() * v * YR / MSUN / 3, None)
    aT.legend(handles=[plt.Line2D([], [], color='C0', lw=2, label='maximum likelihood'),
                       plt.Line2D([], [], color='C1', lw=1.5, alpha=0.7, label='posterior draws')], fontsize=legendfontsize)
    # slice through the maximum-likelihood density
    o = prof[0]
    sc = 10.**np.floor(np.log10(o['r'][-1]))                # slice axes in units of sc cm
    rc, L = o['r'] / sc, 1.05 * o['r'][-1] / sc
    xx = np.linspace(-L, L, 801)
    R = np.hypot(*np.meshgrid(xx, xx))
    img = np.where((R >= rc[0]) & (R <= rc[-1]), 10**np.interp(np.log10(np.maximum(R, rc[0] / 10)), np.log10(rc), np.log10(o['rho'])), np.nan)
    im = aS.imshow(img, extent=[-L, L, -L, L], origin='lower', cmap='magma', norm=LogNorm(o['rho'].min(), o['rho'].max()))
    aS.set_aspect('equal')
    aS.set_xlabel(f'x ($10^{{{np.log10(sc):.0f}}}$ cm)', fontsize=labelfontsize)
    aS.set_ylabel(f'z ($10^{{{np.log10(sc):.0f}}}$ cm)', fontsize=labelfontsize)
    cb = fig.colorbar(im, ax=aS, shrink=0.85, pad=0.03)
    cb.set_label(r'$\rho_d$ (g cm$^{-3}$)', fontsize=labelfontsize)
    cb.ax.tick_params(labelsize=tickfontsize)
    for a in (aT, aR, aM, aS):
        a.tick_params(axis='both', which='both', labelsize=tickfontsize)
    fig.savefig(fname, bbox_inches='tight', dpi=400)


def main():
    rerun = '--rerun' in sys.argv
    phot = load_phot(instruments=['NIRCam', 'MIRI'], name=f'')
    det, ul = ~phot['uplim'], phot['uplim']
    sig = np.hypot(phot['fluxerr'], FLOOR * phot['flux'])

    fits = {}
    for name, (grid, label, c, ls) in GRIDS.items():
        n = fit(grid, phot, rerun)
        p, m, lam, sed = ml_sed(n)
        smp = n.results.samples_equal(rstate=np.random.default_rng(0))     # seeded: reproducible draws and cache
        print(f'\n{name} ({grid}): log Z {n.results.logz[-1]:.2f}, ML chi2 {chi2_radmc(n.phot, m):.1f}')
        print('    ML: ' + ', '.join(f'{k} {v:.4g}' for k, v in p.items()))
        print('    16/50/84: ' + '; '.join(f'{k} ' + '/'.join(f'{q:.4g}' for q in np.percentile(smp[:, i], [16, 50, 84]))
                                          for i, k in enumerate(n.model_fit_params)))
        fits[name] = (p, m, lam, sed, chi2_radmc(n.phot, m))
        if name == 'two shell':
            idx = np.random.default_rng(1).choice(len(smp), N_DRAW, replace=False)
            draws = [model_sed(n, th)[3] for th in smp[idx]]
            prof = structure(n, [n.results.samples[np.argmax(n.results.logl)]] + list(smp[idx]), rerun)

    # --- plot: SED + ML fits (top), residuals in sigma (bottom)
    legendfontsize = 12
    tickfontsize = 14
    labelfontsize = 15
    fig, (ax, rx) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1], figsize=(6, 5))
    ax.errorbar(phot['wave'][det], phot['flux'][det], yerr=[phot['err_lo'][det], phot['err_hi'][det]],
                fmt='o', mfc='royalblue', mec='black', ms=6, zorder=5, label='NIRCam + MIRI photometry')
    ax.errorbar(phot['wave'][ul], phot['flux'][ul], yerr=0.3 * phot['flux'][ul], uplims=True,
                fmt='_', color='royalblue', ms=8, zorder=5, alpha=0.8)
    lam = fits['two shell'][2]
    for d in draws:
        ax.plot(lam, d, color='C1', lw=0.5, alpha=0.25, zorder=1)
    for name, (grid, label, c, ls) in GRIDS.items():
        p, m, lam, sed, chi2 = fits[name]
        ax.plot(lam, sed, color=c, ls=ls, label=f'{label}, $\\chi^2$ = {chi2:.1f}', lw=1.8, zorder=3)
        rx.plot(phot['wave'][det], ((phot['flux'] - m) / sig)[det], 'o' + ls, color=c, ms=4)
    rx.axhline(0, color='k', lw=0.8)
    ax.set(xscale='log', yscale='log', xlim=(1.0, 30), ylim=(0.05, 200))
    ax.set_ylabel(r'$F_\nu$ ($\mu$Jy)', fontsize=labelfontsize)
    rx.set(xscale='log', xlim=(1.0, 30), ylim=(-3, 3))
    rx.set_xlabel(r'$\lambda$ ($\mu$m)', fontsize=labelfontsize)
    rx.set_ylabel(r'$\Delta / \sigma$', fontsize=labelfontsize)
    plt.subplots_adjust(hspace=0.09)
    fig.align_ylabels([ax, rx])
    ax.legend(fontsize=legendfontsize, loc='upper left', labelspacing=0.3, framealpha=0.9)
    for a in (ax, rx):
        a.tick_params(axis='both', which='both', labelsize=tickfontsize)
    fig.savefig(HERE / 'two_shell_fit.png', bbox_inches='tight', dpi=400)
    plot_structure(prof, HERE / 'two_shell_structure.png', labelfontsize, tickfontsize, legendfontsize)


if __name__ == '__main__':
    main()
