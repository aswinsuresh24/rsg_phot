'''
Dust mass of the SN 2026sqf progenitor CSM warmer than T_C, the dust the SED constrains, from the cached posteriors and
kappa_V of dust_mass.py (silicate and carbon single shells and wind + shells). Colder dust is left out: it emits beyond
the MIRI bands, so the SED does not limit it (the total masses of dust_mass.py grow with the unconstrained outer radius
up to the grid edge). For each posterior sample, with eta(y) the DUSTY density profile in y = r / R_in normalised to
int eta dy = 1 and y_C where its DUSTY dust temperature T_d(y) falls to T_C,

    M_d(T_d > T_C) = 4 pi R_in^2 (tau_V / kappa_V) int_1^{y_C} eta y^2 dy

T_C = 100 K: the coldest temperature the 18-25 um photometry still limits (optically thin dust at 100 K under the F1800W
flux and the F2100W / F2550W limits: <~ 0.02 Msun, rising to ~0.1 Msun at 80 K and ~10 Msun at 50 K) and where the
single-shell and wind + shell posteriors of each dust agree on M_d(T_d > T_C) (they part by up to an order of magnitude
at 50 K, where the single shells' cold outer dust enters).

T_d(y) and R_in = r1 sqrt(L / 1e4 Lsun) come from one DUSTY radial run per sample (single_shell_fit.run_radial): the
maximum likelihood and N_T posterior draws, the first 100 the draws of the structure figures (their runs reused from the
structure caches), the rest seeded draws from the remaining samples. Runs are cached per sample in CACHE / RADIAL_CACHE.

python dust_mass_inner.py   (synphot env)  -> printed percentiles, plots/dust_mass_inner.png
'''
import pickle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

from dust_mass import FITS
from single_shell_fit import CACHE, HERE, MSUN, fit, load_phot, radial, radial_amC, run_radial
from two_shell_fit import GEO, kappa_v
from rsg_phot.dust_twoshell import windshell_density_profile

T_C = 100.                   # K: lower dust temperature of the constrained mass
ROW_MIN = 2.2                # ridgeline: smallest row height (probability per dex), room for the row's two text lines
N_T = 300                    # posterior draws per fit (plus the maximum likelihood)
RADIAL_CACHE = 'tcut_radial.pkl'
# grid: (structure-figure radial cache reused for its tasks, radial-run function name)
RUNS = {'twoshell_SilOw_cor15': ('two_shell_radial.pkl', 'radial_twoshell'),
        'shell_SilOw_cor15': ('single_shell_radial.pkl', 'radial'),
        'twoshell_amC': ('two_shell_radial_amC.pkl', 'radial_twoshell_amC'),
        'shell_amC': ('single_shell_radial_amC.pkl', 'radial_amC')}


def radial_twoshell(task, mix='silicate'):
    # wind + shell (Teff, T_in, tau_V, f_wind, y_shell, gap, Y_shell): run_radial with the dust_mixes preset mix
    from rsg_phot.dust_twoshell import twoshell_likelihood
    teff, tin, tau, fw, ys, g, Ys = task
    return run_radial(twoshell_likelihood, {'temp': teff, 'dust_temp': tin, 'tau': tau, 'f_wind': fw, 'y_shell': ys,
                                            'gap': g, 'Y_shell': Ys}, mix=mix)


def radial_twoshell_amC(task):
    # pure-amC wind + shell: radial_twoshell with the dust_mixes 'amC' preset
    return radial_twoshell(task, 'amC')


FUNCS = {'radial': radial, 'radial_amC': radial_amC, 'radial_twoshell': radial_twoshell,
         'radial_twoshell_amC': radial_twoshell_amC}


def draws(n):
    # maximum likelihood and N_T posterior draws: the structure figures' 100 (same seeds), then seeded draws from the rest
    smp = n.results.samples_equal(rstate=np.random.default_rng(0))
    first = np.random.default_rng(1).choice(len(smp), 100, replace=False)
    rest = np.setdiff1d(np.arange(len(smp)), first)
    more = np.random.default_rng(2).choice(rest, N_T - 100, replace=False)
    return np.vstack([n.results.samples[np.argmax(n.results.logl)], smp[first], smp[more]])


def tasks_of(n, thetas):
    # DUSTY radial-run tasks of the samples thetas, in the task layout of the structure caches
    col = {k: i for i, k in enumerate(n.model_fit_params)}
    if 'f_wind' in col:
        teff = n.model.meta['temp']
        tin = [n.fixed['dust_temp']] * len(thetas) if 'dust_temp' in n.fixed else thetas[:, col['dust_temp']]
        return [(teff, float(t)) + tuple(float(th[col[k]]) for k in ('tau_V',) + GEO) for th, t in zip(thetas, tin)]
    return [tuple(float(th[col[k]]) for k in ('temperature', 'dust_temp', 'tau_V', 's', 'Y')) for th in thetas]


def profiles(grid, tasks):
    # (r1, y, T_d) of each task: from the per-sample cache or the structure cache, the rest run in parallel and cached
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    path = CACHE / RADIAL_CACHE
    store = pickle.load(open(path, 'rb')) if path.exists() else {}
    known = store.setdefault(grid, {})
    struct = pickle.load(open(CACHE / RUNS[grid][0], 'rb'))
    for t, pr in zip(struct['tasks'], struct['prof']):
        known.setdefault(tuple(t), pr)
    todo = [t for t in dict.fromkeys(tasks) if t not in known]
    if todo:
        print(f'{grid}: {len(todo)} DUSTY radial runs', flush=True)
        with ProcessPoolExecutor(9, mp_context=mp.get_context('spawn')) as ex:
            for t, pr in zip(todo, ex.map(FUNCS[RUNS[grid][1]], todo)):
                known[t] = pr
        pickle.dump(store, open(path, 'wb'))
    return [known[t] for t in tasks]


def eta_y2_inner(p, y_c, nu=500):
    # int_1^{y_c} eta y^2 dy (eta normalised to int eta dy = 1) for each sample of the parameter dict p
    if 'f_wind' in p:
        out = []
        for g, yc in zip(zip(*(p[k] for k in GEO)), y_c):
            y, eta, _ = windshell_density_profile(*g)
            f = eta * y**2
            cum = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(y))])
            out.append(np.interp(yc, y, cum) / np.trapezoid(eta, y))   # beyond the outer edge: the whole profile
        return np.array(out)
    # single power-law shell y^-s from 1 to Y, integrated in ln y (the ln-range factors no longer cancel)
    u = np.linspace(0, 1, nu + 1)
    s, Y = p['s'][:, None], p['Y'][:, None]
    yc = np.clip(y_c, 1, p['Y'])[:, None]
    num = np.trapezoid(yc**(u * (3 - s)), u, axis=1) * np.log(yc[:, 0])
    den = np.trapezoid(Y**(u * (1 - s)), u, axis=1) * np.log(Y[:, 0])
    return num / den


def warm_mass(n, grid, kappa):
    # M_d(T_d > T_C) (Msun) of the maximum likelihood (first) and the N_T draws of the fit n
    thetas = draws(n)
    prof = profiles(grid, tasks_of(n, thetas))
    p = {**n.fixed, **dict(zip(n.model_fit_params, thetas.T))}
    p = {k: np.broadcast_to(v, len(thetas)).astype(float) for k, v in p.items()}
    R_in = np.array([r1 for r1, _, _ in prof]) * np.sqrt(10**(p['luminosity'] - 4))
    # y where T_d (decreasing outward) falls to T_C; a profile warmer than T_C throughout counts whole
    y_c = np.array([1e30 if td[-1] > T_C else 10**np.interp(-np.log10(T_C), -np.log10(td), np.log10(yd))
                    for _, yd, td in prof])
    return 4 * np.pi * R_in**2 * p['tau_V'] / kappa * eta_y2_inner(p, y_c) / MSUN


def main():
    phot = load_phot(instruments=['NIRCam', 'MIRI'], name='')
    logm = {}
    for grid, (label, c, ls, nk) in FITS.items():
        m = warm_mass(fit(grid, phot), grid, kappa_v(nk=nk))
        logm[grid] = np.log10(m[1:])
        lo, med, hi = np.percentile(m[1:], [16, 50, 84])
        print(f'{label}: M_d(T_d > {T_C:g} K) = {med:.3g} ({lo:.3g}-{hi:.3g}) Msun; maximum likelihood {m[0]:.3g}')

    # ridgeline: one row per fit, the KDE of log10 M_d (probability per dex, one scale for all rows; the y axis restarts
    # from 0 on each row's baseline), median tick and 16-84th percentile bar
    # on the row baseline, the fit's label and its median and interval on the left, where the rows are empty
    from scipy.stats import gaussian_kde
    tickfontsize = 14
    labelfontsize = 15
    textfontsize = 12
    every = np.concatenate(list(logm.values()))
    x = np.linspace(every.min() - 0.2, every.max() + 0.2, 600)
    kde = {grid: gaussian_kde(v)(x) for grid, v in logm.items()}
    height = [max(1.1 * kde[grid].max(), ROW_MIN) for grid in FITS]
    base = np.cumsum([0] + height[:0:-1])[::-1]              # row baselines, first fit on top
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (grid, (label, c, ls, nk)) in enumerate(FITS.items()):
        y0, k = base[i], kde[grid]
        ax.fill_between(x, y0, y0 + k, color=c, alpha=0.3, lw=0, zorder=2 * i)
        ax.plot(x, y0 + k, color=c, ls=ls, lw=1.5, zorder=2 * i + 1)
        ax.axhline(y0, color='grey', lw=0.6, zorder=0)
        lo, med, hi = np.percentile(logm[grid], [16, 50, 84])
        ax.plot([lo, hi], [y0 + 0.13] * 2, color=c, lw=3, solid_capstyle='butt', zorder=2 * i + 1)
        ax.plot([med] * 2, [y0, y0 + np.interp(med, x, k)], color=c, lw=1.5, zorder=2 * i + 1)
        ax.text(x[0] + 0.06, y0 + 1.6, label, color=c, fontsize=textfontsize, va='center', ha='left')
        e = np.floor(med)
        ax.text(x[0] + 0.06, y0 + 0.8, rf'${10**(med - e):.1f}^{{+{10**(hi - e) - 10**(med - e):.1f}}}'
                rf'_{{-{10**(med - e) - 10**(lo - e):.1f}}}\times10^{{{e:.0f}}}\,M_\odot$', color=c, fontsize=textfontsize,
                va='center', ha='left')
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-0.3, base[0] + height[0])
    ticks = [(y0, t) for y0, h in zip(base, height) for t in range(int(h - 0.5) + 1)]      # clear of the next row's 0
    ax.set_yticks([y0 + t for y0, t in ticks], [f'{t}' for _, t in ticks])
    ax.set_yticks([y0 + t + 0.5 for y0, t in ticks], minor=True)
    ax.set_ylabel('Probability density', fontsize=labelfontsize)
    ax.set_xlabel(rf'$M_d$ ($T_d > {T_C:g}$ K) ($M_\odot$)', fontsize=labelfontsize)
    ax.xaxis.set_major_locator(MultipleLocator(1))         # the x data are log10 M_d: decades, labelled 10^x
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'$10^{{{x:.0f}}}$'))
    ax.xaxis.set_minor_locator(FixedLocator(np.log10(np.outer(10.**np.arange(-8, 5), np.arange(2, 10)).ravel())))
    ax.tick_params(axis='both', which='both', labelsize=tickfontsize)
    fig.savefig(HERE / 'dust_mass_inner.png', bbox_inches='tight', dpi=400)


if __name__ == '__main__':
    main()
