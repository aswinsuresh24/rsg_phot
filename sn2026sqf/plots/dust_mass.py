'''
Dust mass of the SN 2026sqf progenitor CSM from the cached posteriors of the silicate single-shell and wind + shell fits
(single_shell_fit.py, two_shell_fit.py). For each equal-weight posterior sample, with eta(y) the DUSTY density profile in
y = r / R_in normalised to int eta dy = 1 and tau_V the radial optical depth,

    M_d = 4 pi R_in^2 (tau_V / kappa_V) int eta y^2 dy

R_in is interpolated on the fit's grid and scaled as sqrt(L). eta: y^-s from 1 to Y (single shell); the tabulated profile
DUSTY reads (dust_twoshell.windshell_density_profile, wind + shell). kappa_V: two_shell_fit.kappa_v, the Mie extinction
of the KMH silicate mix at 0.55 um per gram of dust. The wind + shell mass is also split at y_shell into the wind (with
the numerical gap fill) and the shell.

python dust_mass.py   (synphot env)  -> printed percentiles, plots/dust_mass.png
'''
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

from single_shell_fit import HERE, fit, load_phot
from two_shell_fit import GEO, GRIDS, MSUN, kappa_v
from rsg_phot.dust_twoshell import windshell_density_profile


def y2_mean(p, nu=500):
    # {component: int eta y^2 dy / int eta dy} for each sample of the parameter dict p. Wind + shell: split at y_shell
    if 'f_wind' in p:
        out = []
        for g in zip(*(p[k] for k in GEO)):
            y, eta, _ = windshell_density_profile(*g)
            f, j = eta * y**2, np.searchsorted(y, g[1])
            out.append(np.array([np.trapezoid(f[:j + 1], y[:j + 1]), np.trapezoid(f[j:], y[j:])]) / np.trapezoid(eta, y))
        return dict(zip(('wind', 'shell'), np.array(out).T))
    u = np.linspace(0, 1, nu + 1)                       # integrated in ln y
    y, s = p['Y'][:, None]**u, p['s'][:, None]
    return {'total': np.trapezoid(y**(3 - s), u, axis=1) / np.trapezoid(y**(1 - s), u, axis=1)}


def dust_mass(n, kappa):
    # {component: M_d (Msun)} of each equal-weight posterior sample of the fit n (seeded as in the fit scripts)
    smp = n.results.samples_equal(rstate=np.random.default_rng(0))
    p = {**n.fixed, **dict(zip(n.model_fit_params, smp.T))}
    R_in = n.model.r_in(p['luminosity'], *(p[n.GRID_NAMES.get(k, k)] for k in n.model.AXES))
    m = {k: 4 * np.pi * R_in**2 * p['tau_V'] / kappa * v / MSUN for k, v in y2_mean(p).items()}
    return {'total': sum(m.values()), **m} if len(m) > 1 else m


def main():
    phot = load_phot(instruments=['NIRCam', 'MIRI'], name='')
    kappa = kappa_v()
    print(f'kappa_V = {kappa:.0f} cm^2/g')
    logm, parts = {}, {}
    for name, (grid, label, c, ls) in GRIDS.items():
        m = dust_mass(fit(grid, phot), kappa)
        logm[name] = np.log10(m['total'])
        parts.update({k: np.log10(v) for k, v in m.items() if k != 'total'})
        for k, v in [(name, logm[name])] + [(k, np.log10(x)) for k, x in m.items() if k != 'total']:
            lo, med, hi = np.percentile(v, [16, 50, 84])
            print(f'{k}: log M_d = {med:.2f} -{med - lo:.2f} +{hi - med:.2f}   M_d = {10**med:.3g} ({10**lo:.3g}-{10**hi:.3g}) Msun')

    legendfontsize = 12
    tickfontsize = 14
    labelfontsize = 15
    fig, ax = plt.subplots(figsize=(6, 4))
    every = list(logm.values()) + list(parts.values())
    bins = np.linspace(min(map(np.min, every)), max(map(np.max, every)), 60)
    for name, (grid, label, c, ls) in GRIDS.items():
        ax.hist(logm[name], bins=bins, density=True, histtype='step', color=c, ls=ls, lw=1.5, label=label)
    for k, c in (('wind', 'C1'), ('shell', 'C2')):
        ax.hist(parts[k], bins=bins, density=True, histtype='step', color=c, lw=1.5, label=k.capitalize())
    ax.set_xlabel(r'$M_d$ ($M_\odot$)', fontsize=labelfontsize)
    ax.xaxis.set_major_locator(MultipleLocator(1))         # the x data are log10 M_d: decades, labelled 10^x
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'$10^{{{x:.0f}}}$'))
    ax.xaxis.set_minor_locator(FixedLocator(np.log10(np.outer(10.**np.arange(-8, 5), np.arange(2, 10)).ravel())))
    ax.set_ylabel('Posterior density', fontsize=labelfontsize)
    ax.legend(fontsize=legendfontsize, loc='upper right', labelspacing=0.3, framealpha=0.9)
    ax.tick_params(axis='both', which='both', labelsize=tickfontsize)
    fig.savefig(HERE / 'dust_mass.png', bbox_inches='tight', dpi=400)


if __name__ == '__main__':
    main()
