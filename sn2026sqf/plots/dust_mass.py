'''
Dust mass of the SN 2026sqf progenitor CSM from the cached posteriors of the silicate and amC single-shell fits
(single_shell_fit.py) and wind + shell fits (two_shell_fit.py setup; amC grid twoshell_amC). For each equal-weight posterior sample, with
eta(y) the DUSTY density profile in y = r / R_in normalised to int eta dy = 1 and tau_V the radial optical depth,

    M_d = 4 pi R_in^2 (tau_V / kappa_V) int eta y^2 dy

R_in is interpolated on the fit's grid and scaled as sqrt(L). eta: y^-s from 1 to Y (single shell); the tabulated profile
DUSTY reads (dust_twoshell.windshell_density_profile, wind + shell). kappa_V: single_shell_fit.kappa_v, the Mie extinction
of the fit's KMH mix (silicate or pure amC) at 0.55 um per gram of dust.

python dust_mass.py   (synphot env)  -> printed percentiles, plots/dust_mass.png
'''
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

from single_shell_fit import HERE, NK_CARBON, fit, load_phot
from two_shell_fit import GEO, MSUN, kappa_v
from rsg_phot.dust_twoshell import windshell_density_profile

# grid: (label, colour, line style, n,k mix for kappa_V; None = silicate). Colour = dust as in the fit plots (silicate
# #20A4F3, amC #FF5A5F), line style = geometry (wind + shell solid, single shell dashed)
FITS = {'twoshell_SilOw_cor15': ('Silicate wind + shell', '#20A4F3', '-', None),
        'shell_SilOw_cor15': ('Silicate single shell', '#20A4F3', '--', None),
        'twoshell_amC': ('Carbon wind + shell', '#FF5A5F', '-', NK_CARBON),
        'shell_amC': ('Carbon single shell', '#FF5A5F', '--', NK_CARBON)}


def y2_mean(p, nu=500):
    # int eta y^2 dy / int eta dy for each sample of the parameter dict p (wind + shell or single power-law shell)
    if 'f_wind' in p:
        out = []
        for g in zip(*(p[k] for k in GEO)):
            y, eta, _ = windshell_density_profile(*g)
            out.append(np.trapezoid(eta * y**2, y) / np.trapezoid(eta, y))
        return np.array(out)
    u = np.linspace(0, 1, nu + 1)                       # integrated in ln y
    y, s = p['Y'][:, None]**u, p['s'][:, None]
    return np.trapezoid(y**(3 - s), u, axis=1) / np.trapezoid(y**(1 - s), u, axis=1)


def dust_mass(n, kappa):
    # M_d (Msun) of each equal-weight posterior sample of the fit n (seeded as in the fit scripts)
    smp = n.results.samples_equal(rstate=np.random.default_rng(0))
    p = {**n.fixed, **dict(zip(n.model_fit_params, smp.T))}
    R_in = n.model.r_in(p['luminosity'], *(p[n.GRID_NAMES.get(k, k)] for k in n.model.AXES))
    return 4 * np.pi * R_in**2 * p['tau_V'] / kappa * y2_mean(p) / MSUN


def main():
    phot = load_phot(instruments=['NIRCam', 'MIRI'], name='')
    logm = {}
    for grid, (label, c, ls, nk) in FITS.items():
        kappa = kappa_v(nk=nk)
        logm[grid] = np.log10(dust_mass(fit(grid, phot), kappa))
        lo, med, hi = np.percentile(logm[grid], [16, 50, 84])
        print(f'{label} (kappa_V {kappa:.0f} cm^2/g): log M_d = {med:.2f} -{med - lo:.2f} +{hi - med:.2f}   '
              f'M_d = {10**med:.3g} ({10**lo:.3g}-{10**hi:.3g}) Msun')

    legendfontsize = 12
    tickfontsize = 14
    labelfontsize = 15
    fig, ax = plt.subplots(figsize=(6, 4))
    every = list(logm.values())
    bins = np.linspace(min(map(np.min, every)), max(map(np.max, every)), 60)
    for grid, (label, c, ls, nk) in FITS.items():
        h, _ = np.histogram(logm[grid], bins=bins, density=True)    # step line (patch outlines drop the dash style)
        ax.step(bins, np.r_[0, h], where='pre', color=c, ls=ls, lw=1.5)
    ax.set_xlabel(r'$M_d$ ($M_\odot$)', fontsize=labelfontsize)
    ax.xaxis.set_major_locator(MultipleLocator(1))         # the x data are log10 M_d: decades, labelled 10^x
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'$10^{{{x:.0f}}}$'))
    ax.xaxis.set_minor_locator(FixedLocator(np.log10(np.outer(10.**np.arange(-8, 5), np.arange(2, 10)).ravel())))
    ax.set_ylabel('Posterior density', fontsize=labelfontsize)
    ax.set_ylim(0, None)
    ax.legend(handles=[plt.Line2D([], [], color=c, ls=ls, lw=1.5, label=label) for label, c, ls, _ in FITS.values()],
              fontsize=legendfontsize, loc='upper right', labelspacing=0.3, framealpha=0.9)
    ax.tick_params(axis='both', which='both', labelsize=tickfontsize)
    fig.savefig(HERE / 'dust_mass.png', bbox_inches='tight', dpi=400)


if __name__ == '__main__':
    main()
