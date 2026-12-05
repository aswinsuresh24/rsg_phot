'''
Variability of the SN 2026sqf progenitor between the MIRI (2024-04-12) and NIRCam (2026-03-20) epochs: how much can
Teff and L change? Silicate single-shell DUSTY grid (shell_SilOw_cor15, the silicate grid with a Teff axis), with the
photometry, host extinction, distance and 5% model error of plots/single_shell_fit.py. Each epoch's model is fitted to
its own bands only (MIRI: 2024, NIRCam: 2026), in four versions:

  coast     the shell (R_in and R_out) coasts outward at V_COAST from 2024 to 2026 with its dust mass and density power
            s kept. Parameters: 2024 Teff, T_in, tau_V, s, Y, log L, and 2026 Teff, log L
  outer     R_in fixed and R_out coasting at V_COAST, with the density profile kept (the wind keeps feeding the shell,
            tau_V gains the new column). Parameters as coast
  separate  independent single shells at the two epochs (2 x 6 parameters), tied by a secondary loss: each epoch's model
            against the other epoch's bands, Gaussian in ln flux with tolerance SIG_VAR (limits one-sided; --sig sets it)
  full      as separate, but each epoch's model is fitted to the full SED with the photometric likelihood (the strict
            limit of separate; its log Z counts the data twice, so it is not comparable with the others)

In coast and outer the 2026 T_in is the one that puts the dust at the evolved R_in for the 2026 Teff and L (R_in
inverted on the grid). Priors as the fits (grid ranges; log in T_in, tau_V, Y; 2026 Teff and log L as 2024). Nested
sampling (dynesty, nlive 500, seed 1), cached in sn2026sqf/data and reused unless --rerun or the settings change.

--carbon fits the carbon single-shell grid (amC + 20% SiC, COMARCS) instead, --amC the pure amC single-shell grid of the paper
(shell_amC, single_shell_fit.py); caches are named by grid.

python variability.py [--carbon | --amC] [--sig SIG_VAR] [--rerun] [--noplot]   (synphot env)  -> printed posteriors,
plots/variability[_carbon | _amC].png
'''
import pickle
import sys
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import log_ndtr
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'plots'))
from single_shell_fit import CACHE, FLOOR, chi2_radmc, fit, load_phot, model_sed

GRIDS = {'silicate': 'shell_SilOw_cor15', 'carbon': 'shell_amC_SiC20', 'amC': 'shell_amC'}
V_COAST = 50.                 # km/s
SIG_VAR = 0.3                 # separate: ln-flux tolerance (~0.3 mag) of each epoch's model on the other epoch's bands
VERSIONS = {'coast': ('Coasting shell', 'C0'), 'outer': ('Coasting outer edge', 'C2'), 'separate': ('Separate epochs', 'C3'),
            'full': ('Full-SED epochs', 'C1')}
PARS = ['temperature', 'dust_temp', 'tau_V', 's', 'Y', 'luminosity']    # the grid's parameters, in n.model_fit_params order
TIN = np.geomspace(150., 1500., 20)          # T_in nodes for inverting R_in (T_in recovered to 0.1%)
AU = 1.495979e13


def moment(k, s, Y):
    # int_1^Y y^(k - s) dy
    a = k + 1 - s
    return np.log(Y) if abs(a) < 1e-6 else np.expm1(a * np.log(Y)) / a


def evolve(n, th, teff2, logl2, mode, dt):
    # 2026 parameters (PARS order) from the 2024 ones th, for coast / outer; None if outside the grid
    teff, tin, tau, s, Y, logl = th
    r1 = n.model.r_in(logl, teff, tin, tau, s, Y)
    dr = V_COAST * 1e5 * dt
    r2 = r1 + dr if mode == 'coast' else r1
    Y2 = (Y * r1 + dr) / r2
    if mode == 'coast':       # same dust mass, M ~ R_in^2 tau <y^2>
        tau2 = tau * (r1 / r2)**2 * moment(2, s, Y) / moment(0, s, Y) * moment(0, s, Y2) / moment(2, s, Y2)
    else:                     # same density profile out to the new outer edge
        tau2 = tau * moment(0, s, Y2) / moment(0, s, Y)
    rt = n.model.r_in(logl2, teff2, TIN, tau2, s, Y2)               # R_in falls with T_in
    ok = np.isfinite(rt)
    if ok.sum() < 2 or not np.isfinite(r2) or not rt[ok].min() <= r2 <= rt[ok].max():
        return None
    tin2 = 10**np.interp(np.log10(r2), np.log10(rt[ok][::-1]), np.log10(TIN[ok][::-1]))
    return np.array([teff2, tin2, float(tau2), s, float(Y2), logl2])


def epochs(n, theta, mode, dt):
    # (2024, 2026) parameter vectors of the sample theta
    return (theta[:6], theta[6:]) if mode in ('separate', 'full') else (theta[:6], evolve(n, theta[:6], *theta[6:], mode, dt))


def lnl(m, phot, sel):
    # nest's flux likelihood on the bands sel: Gaussian detections with the model error, one-sided limits
    sig = np.sqrt(phot['fluxerr']**2 + (FLOOR * m)**2)
    z = (phot['flux'] - m) / sig
    det, lim = sel & ~phot['uplim'], sel & phot['uplim']
    return -0.5 * np.sum(z[det]**2) - np.sum(np.log(np.sqrt(2 * np.pi) * sig[det])) + np.sum(log_ndtr(z[lim]))


def cross(m, phot, sel, sig):
    # secondary loss: a model against the other epoch's bands sel, in ln flux with tolerance sig, limits one-sided
    d = np.log(m / phot['flux'])
    d = np.where(phot['uplim'], np.clip(d, 0, None), d)
    return -0.5 * np.sum((d[sel] / sig)**2)


def loglike(theta, n, mode, dt, sig=SIG_VAR):
    a, b = epochs(n, theta, mode, dt)
    if b is None:
        return n.LOGL_FAIL
    with np.errstate(invalid='ignore', divide='ignore'):
        ma, mb = n.model_flux(a), n.model_flux(b)
    if not np.all(np.isfinite(ma) & np.isfinite(mb)):
        return n.LOGL_FAIL
    P, miri = n.phot, n.phot['instrument'] == 'MIRI'
    if mode == 'full':
        return lnl(ma, P, miri | ~miri) + lnl(mb, P, miri | ~miri)
    out = lnl(ma, P, miri) + lnl(mb, P, ~miri)
    return out + (cross(ma, P, ~miri, sig) + cross(mb, P, miri, sig) if mode == 'separate' else 0.)


def priors(n, mode):
    # (lo, hi, log) per parameter: the grid's bounds and the fit's prior types
    one = [(*n.bounds[k], n.priors[k] == 'log') for k in PARS]
    return one * 2 if mode in ('separate', 'full') else one + [one[0], one[5]]


def transform(u, pri):
    lo, hi, lg = np.array(pri, dtype=float).T
    return np.where(lg > 0, lo * (hi / lo)**u, lo + u * (hi - lo))


def run(n, mode, dt, sig=SIG_VAR, rerun=False):
    # dynesty results of one version, cached in CACHE with its settings (separate: one file per sig)
    import dynesty
    import dynesty.pool
    grid, sig = Path(n.model.gridfile).stem, sig if mode == 'separate' else SIG_VAR
    tag = f'{mode}_sig{sig:g}' if mode == 'separate' else mode
    f, settings = CACHE / f'variability_{grid}_{tag}.pkl', (grid, n.phot['index'], V_COAST, sig, dt)
    if not rerun and f.exists() and pickle.load(open(f, 'rb'))['settings'] == settings:
        return pickle.load(open(f, 'rb'))['results']
    pri = priors(n, mode)
    with dynesty.pool.Pool(9, partial(loglike, n=n, mode=mode, dt=dt, sig=sig), partial(transform, pri=pri)) as pool:
        s = dynesty.NestedSampler(pool.loglike, pool.prior_transform, len(pri), pool=pool, nlive=500, bound='multi',
                                  sample='rwalk', rstate=np.random.default_rng(1))
        s.run_nested(dlogz=0.1, print_progress=False)
    pickle.dump({'settings': settings, 'results': s.results}, open(f, 'wb'))
    return s.results


def pct(x):
    lo, med, hi = np.percentile(x, [16, 50, 84])
    return f'{med:8.4g} -{med - lo:<7.3g} +{hi - med:<7.3g}'


def main():
    rerun = '--rerun' in sys.argv
    phot = load_phot(instruments=['NIRCam', 'MIRI'], name='')
    mix = 'amC' if '--amC' in sys.argv else 'carbon' if '--carbon' in sys.argv else 'silicate'
    sig = float(sys.argv[sys.argv.index('--sig') + 1]) if '--sig' in sys.argv else SIG_VAR
    n = fit(GRIDS[mix], phot)                  # static single-shell fit: the nest object for the grid and the photometry
    assert n.model_fit_params == PARS
    P, miri = n.phot, n.phot['instrument'] == 'MIRI'
    dt = (np.median(P['mjd'][~miri]) - np.median(P['mjd'][miri])) * 86400
    print(f'dt = {dt / 3.156e7:.2f} yr; coasting distance {V_COAST * 1e5 * dt / AU:.1f} au')

    post, ml = {}, {}
    for mode in VERSIONS:
        res = run(n, mode, dt, sig, rerun)
        smp = res.samples_equal(rstate=np.random.default_rng(0))
        a, b = (np.array(x) for x in zip(*[ab for ab in (epochs(n, th, mode, dt) for th in smp) if ab[1] is not None]))
        post[mode], ml[mode] = (a, b), epochs(n, res.samples[np.argmax(res.logl)], mode, dt)
        m = np.where(miri, n.model_flux(ml[mode][0]), n.model_flux(ml[mode][1]))
        print(f'\n{mode}' + (f' (sig {sig:g})' if mode == 'separate' else '') + f': log Z {res.logz[-1]:.2f}, ML chi2 {chi2_radmc(P, m):.1f}  (2024 | 2026 | 2026 - 2024)')
        rin = [n.model.r_in(x[:, 5], *x[:, :5].T) / AU for x in (a, b)]
        for k, (x1, x2) in zip(PARS + ['R_in (au)'], list(zip(a.T, b.T)) + [rin]):
            print(f'    {k:12s} {pct(x1)} | {pct(x2)}' + (f' | {pct(x2 - x1)}' if k in ('temperature', 'luminosity') else ''))

    if '--noplot' in sys.argv:
        return

    # --- plot: ML SEDs at both epochs (left), 2026 - 2024 change in Teff and log L, 68% and 95% contours (right)
    legendfontsize = 12
    tickfontsize = 14
    labelfontsize = 15
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={'wspace': 0.28})
    det, ul = ~P['uplim'], P['uplim']
    ax.errorbar(P['wave'][det], P['flux'][det], yerr=[phot['err_lo'][det], phot['err_hi'][det]],
                fmt='o', mfc='royalblue', mec='black', ms=6, zorder=5, label='NIRCam + MIRI photometry')
    ax.errorbar(P['wave'][ul], P['flux'][ul], yerr=0.3 * P['flux'][ul], uplims=True,
                fmt='_', color='royalblue', ms=8, zorder=5, alpha=0.8)
    delta = {mode: np.c_[b[:, 0] - a[:, 0], b[:, 5] - a[:, 5]] for mode, (a, b) in post.items()}
    lo, hi = np.min([d.min(0) for d in delta.values()], 0), np.max([d.max(0) for d in delta.values()], 0)
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 150), np.linspace(lo[1], hi[1], 150))
    for mode, (label, c) in VERSIONS.items():
        for th, ls in zip(ml[mode], ('--', '-')):
            ax.plot(*model_sed(n, th)[2:], color=c, ls=ls, lw=1.5)
        d = delta[mode][np.random.default_rng(0).permutation(len(delta[mode]))[:3000]].T
        k = gaussian_kde(d)
        bx.contour(xx, yy, k(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape),
                   levels=np.percentile(k(d), [5, 32]), colors=c, linewidths=[0.8, 1.5])
        bx.plot([], [], color=c, lw=1.5, label=label)
    for ls, lb in (('--', '2024'), ('-', '2026')):
        ax.plot([], [], color='k', ls=ls, lw=1.5, label=lb)
    ax.set(xscale='log', yscale='log', xlim=(1.0, 30), ylim=(0.05, 200))
    ax.set_xlabel(r'$\lambda$ ($\mu$m)', fontsize=labelfontsize)
    ax.set_ylabel(r'$F_\nu$ ($\mu$Jy)', fontsize=labelfontsize)
    y0, y1 = bx.get_ylim()
    bx.set_ylim(y0, y1 + 0.3 * (y1 - y0))           # room for the legend
    bx.axhline(0, color='grey', lw=0.8, ls=':')
    bx.axvline(0, color='grey', lw=0.8, ls=':')
    bx.set_xlabel(r'$\Delta T_{\rm eff}$ (K)', fontsize=labelfontsize)
    bx.set_ylabel(r'$\Delta \log\,(L/L_\odot)$', fontsize=labelfontsize)
    for a in (ax, bx):
        a.legend(fontsize=legendfontsize, loc='upper left', labelspacing=0.3, framealpha=0.9)
        a.tick_params(axis='both', which='both', labelsize=tickfontsize)
    fig.savefig(HERE.parent / 'plots' / f"variability{'' if mix == 'silicate' else '_' + mix}.png", bbox_inches='tight', dpi=400)


if __name__ == '__main__':
    main()
