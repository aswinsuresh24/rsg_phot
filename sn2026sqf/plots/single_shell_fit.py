'''
DUSTY single-shell fits to the SN 2026sqf progenitor SED (obs.load_phot, NIRCam + MIRI; HST plotted, not fitted):
carbon (pure amC, KMH, MARCS; dust_mixes 'amC') and silicate (Sil-Ow + 15% corundum, MARCS) grids, nested sampling with
rsg_phot.mcmc_nest.nest. Photometry corrected for MW extinction by obs.py; host E(B-V) = 0.02 (R_V 3.1) applied by nest.
D = 17.8 +- 0.6 Mpc, 5% model error, log prior on T_in, nlive 500, seed 1.

Posteriors are cached in sn2026sqf/data (<index>_<tag>_nest.pkl, the index names the distance and host E(B-V)) and
reused unless --rerun. The plot shows each grid's maximum-likelihood SED (full DUSTY SED, interpolated on the grid like
the band fluxes and scaled from the grid distance to D) and residuals.

Structure figure (single_shell_structure.png), carbon and silicate (colours as in the fit plot), at the maximum
likelihood (thick) and N_DRAW posterior draws (thin): dust temperature from DUSTY radial profiles (one DUSTY run per sample, cached in sn2026sqf/data) and dust
density rho_d = tau_V eta(y) / (kappa_V R_in), eta ~ y^-s normalised to int eta dy = 1, R_in = r1 sqrt(L / 1e4 Lsun),
with the density of steady winds of constant dust mass-loss rate at V_WIND (grey dashed). kappa_V: Mie extinction of
the KMH mix (silicate or amC) at 0.55 um per gram of dust. kappa_V and the mass-loss lines (mdot_lines) are shared with
two_shell_fit.py.

python single_shell_fit.py [--rerun]   (synphot env)  -> printed fits, plots/single_shell_fit.png, single_shell_structure.png
'''
import os
import pickle
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from obs import ROOT, load_phot

sys.path.insert(0, str(ROOT))
from rsg_phot.dust import local_pchip
from rsg_phot.mcmc_nest import nest, chi2_radmc

plt.style.use(ROOT / 'jwstrsg.mplstyle')

GRIDS = {'carbon': ('shell_amC', 'amC', '#FF5A5F'),
         'silicate': ('shell_SilOw_cor15', r'Sil-Ow + $15\%\,$Al$_2$O$_3$', '#20A4F3')}
GRID_DIR = ROOT / 'data/dusty_grids/2026sqf'
CACHE = HERE.parent / 'data'
RV, EBV_HOST = 3.1, 0.02
D_MPC, D_ERR = 17.8, 0.6
FLOOR = 0.05
N_DRAW = 100                 # posterior samples drawn for the structure figures
V_WIND = 50.                 # km/s: constant mass-loss lines (here and in two_shell_fit.py)
R_MAX = 1e19                 # cm: outer radius shown in the density panel of the structure figure
AU, MSUN, YR = 1.495979e13, 1.98847e33, 3.15576e7
# silicate mix (dust_mixes 'silicate'): n,k file: (volume fraction, bulk density g cm^-3, directory)
NK = {'OssOdef.nk': (0.8729, 3.3, '/Users/aswin/dustyV2/Lib_nk'), 'cor-c-Koike1995.nk': (0.1271, 4.0, f'{ROOT}/data/optool_lnk')}
# carbon mix (dust_mixes 'amC'): pure amorphous carbon (Zubko ACAR)
NK_CARBON = {'amC-zb2.nk': (1.0, 1.8, '/Users/aswin/dustyV2/Lib_nk')}


def fit(grid, phot, rerun=False):
    # nest on one grid; the posterior is cached in CACHE. Returns the nest object (results loaded)
    n = nest(model=GRID_DIR / f'{grid}.npz', ext=(RV, RV * EBV_HOST), dm=5 * np.log10(D_MPC * 1e6) - 5,
             dmerr=5 / np.log(10) * D_ERR / D_MPC, space='flux', sys_frac=FLOOR)
    n.verbose = False
    n.dirs['backends'] = CACHE
    n.priors['dust_temp'] = 'log'
    n.setup_phot(phot)
    if rerun or not n.results_file(n.phot).exists():
        n.run_nested(phot, nlive=500, dlogz=0.1, npool=9, seed=1)
    else:
        n.results = pickle.load(open(n.results_file(n.phot), 'rb'))['results']
    return n


@lru_cache
def grid_seds(gridfile):
    # full SED array and wavelengths (um) of a grid, read once
    d = np.load(gridfile)
    return d['sed'], d['sed_lambda']


def model_sed(n, theta):
    # parameters, band fluxes and full SED (lam in um, uJy, host-reddened) at the sample theta of n.model_fit_params
    p = {**n.fixed, **dict(zip(n.model_fit_params, theta))}
    G = n.model
    seds, lam = grid_seds(G.gridfile)
    idx, crd, x = [], [], []
    for k in G.AXES:
        c = G.coord(k, G.axes[k])
        xv = float(G.coord(k, p.get(n.GRID_NAMES.get(k, k), np.atleast_1d(G.axes[k])[0])))
        if len(c) == 1:
            idx.append([0])
            continue
        i = int(np.clip(np.searchsorted(c, xv, side='right') - 1, 0, len(c) - 2))
        j = np.arange(max(i - 1, 0), min(i + 3, len(c)))
        idx.append(j); crd.append(c[j]); x.append(xv)
    block = np.log10(np.maximum(seds[np.ix_(*idx)].astype(float), 1e-30))
    block = block.reshape([len(c) for c in crd] + [block.shape[-1]])
    # the grid holds L = 10^logl at its own distance; nest's band fluxes are rescaled to D, so the SED is too
    sed = 10**local_pchip(crd, block, np.array([x]))[0] * 10**(p['luminosity'] - G.meta['logl']) * (G.meta['dist_mpc'] / D_MPC)**2
    return p, n.model_flux(theta), lam, sed * n._rp.extinction_law(lam * 1e4, RV * EBV_HOST, RV)


def ml_sed(n):
    # model_sed at the maximum-likelihood sample
    return model_sed(n, n.results.samples[np.argmax(n.results.logl)])


def kappa_v(q=3.5, amin=0.01, a0=0.1, lam=0.55, na=200, nk=None):
    # V-band extinction opacity (cm^2 per g of dust) of the KMH (q, a0) mix nk (default NK, silicate), Mie theory
    from radmc3dPy.miescat import bhmie
    a = np.geomspace(amin, 20 * a0, na)
    w = a**-q * np.exp(-a / a0) * np.gradient(a)
    w /= w.sum()
    sig = mass = 0.
    for name, (x, rho, d) in (NK if nk is None else nk).items():
        t = np.loadtxt(f'{d}/{name}', skiprows=7)
        m = np.interp(lam, t[:, 0], t[:, 1]) + 1j * np.interp(lam, t[:, 0], t[:, 2])
        qext = np.array([bhmie(np.array(2 * np.pi * ai / lam), m, np.array([0., 180.]))[2] for ai in a])
        sig += x * np.sum(w * qext * np.pi * (a * 1e-4)**2)
        mass += x * rho * np.sum(w * 4 / 3 * np.pi * (a * 1e-4)**3)
    return sig / mass


def run_radial(cls, p, mix='silicate', **kw):
    # one DUSTY model (builder class cls, dust_mixes preset mix, keywords kw) at parameters p (without logl) with the
    # radial table (model.rtb): r1 (cm, L = 1e4 Lsun), y and T_d
    from rsg_phot.dust_mixes import builder_kwargs
    mix = builder_kwargs(mix)
    mix['modeldir'] = str(ROOT / mix['modeldir'])          # the preset path is relative to the repo root
    B = cls(dist=D_MPC * u.Mpc, outdir=f'{ROOT}/data/dusty_grid', workdir=f'{ROOT}/data/dusty_grid/work_tss/{os.getpid()}',
            **mix, **kw)
    wd = B.get_workdir()
    base = os.path.join(wd, 'model')
    p = {**p, 'logl': B.GRID_LOGL, 'input_spec': B.get_input_spec(p['temp'], wd)}
    B.clear_dusty_outputs(base)
    B.setup_dusty_single(base + '.inp', p)
    txt = open(base + '.inp').read()
    open(base + '.inp', 'w').write(txt.replace('fname.r### = 0', 'fname.r### = 1'))
    open(os.path.join(wd, 'dusty.inp'), 'w').write(base)
    subprocess.run(['./dusty'], cwd=wd, capture_output=True)
    tab = np.loadtxt(base + '.rtb', comments='#')
    return B.read_dusty_results(base + '.out')['r1(cm)'], tab[:, 0], tab[:, 5]


def cached_radial(cache, func, tasks, rerun=False):
    # func over tasks (DUSTY radial runs) in parallel, cached in the file cache and reused while the tasks match
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    if not rerun and cache.exists() and pickle.load(open(cache, 'rb'))['tasks'] == tasks:
        return pickle.load(open(cache, 'rb'))['prof']
    with ProcessPoolExecutor(9, mp_context=mp.get_context('spawn')) as ex:
        prof = list(ex.map(func, tasks))
    pickle.dump({'tasks': tasks, 'prof': prof}, open(cache, 'wb'))
    return prof


def radial(task):
    # silicate single shell (Teff, T_in, tau_V, s, Y): run_radial
    from rsg_phot.dust import dusty_likelihood
    teff, tin, tau, s, Y = task
    return run_radial(dusty_likelihood, {'temp': teff, 'dust_temp': tin, 'tau': tau, 'density_power': s, 'shell_thickness': Y},
                      density='powerlaw', shell_thickness=None, accuracy=0.05)


def radial_amC(task):
    # pure-amC single shell: radial with the dust_mixes 'amC' preset
    from rsg_phot.dust import dusty_likelihood
    teff, tin, tau, s, Y = task
    return run_radial(dusty_likelihood, {'temp': teff, 'dust_temp': tin, 'tau': tau, 'density_power': s, 'shell_thickness': Y},
                      mix='amC', density='powerlaw', shell_thickness=None, accuracy=0.05)


def structure(n, thetas, rerun=False, dust='silicate'):
    # radius (cm), dust density (g cm^-3) and T_d (K) of the single shell (dust 'silicate' or 'carbon') at each sample in thetas
    col = {k: i for i, k in enumerate(n.model_fit_params)}
    tasks = [tuple(float(th[col[k]]) for k in ('temperature', 'dust_temp', 'tau_V', 's', 'Y')) for th in thetas]
    if dust == 'carbon':
        prof = cached_radial(CACHE / 'single_shell_radial_amC.pkl', radial_amC, tasks, rerun)
        kap, out = kappa_v(nk=NK_CARBON), []
    else:
        prof = cached_radial(CACHE / 'single_shell_radial.pkl', radial, tasks, rerun)
        kap, out = kappa_v(), []
    for (r1, yd, td), th in zip(prof, thetas):
        ri = r1 * np.sqrt(10**(th[col['luminosity']] - 4))
        y = np.geomspace(1, th[col['Y']], 400)
        eta = y**-th[col['s']] / np.trapezoid(y**-th[col['s']], y)
        out.append(dict(r=y * ri, rho=th[col['tau_V']] * eta / (kap * ri),
                        td=10**np.interp(np.log10(y), np.log10(yd), np.log10(td))))
    return out


def mdot_lines(ax, v_kms=V_WIND, ks=range(-14, 2, 2)):
    # grey dashed rho_d = Mdot_d / (4 pi r^2 v) on the (log r, log rho_d) axes ax for Mdot_d = 10^k Msun/yr (k in ks),
    # within the current limits, each labelled where it enters the panel: below the top edge, or (lines entering through
    # the left edge) just inside the left edge
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    r, v = np.geomspace(x0, x1, 50), v_kms * 1e5
    lab = dict(color='grey', fontsize=10, va='center', zorder=6, bbox=dict(fc='white', ec='none', alpha=0.7, pad=0.5))
    for k in ks:
        mdot = 10.**k * MSUN / YR
        ax.plot(r, mdot / (4 * np.pi * r**2 * v), color='grey', ls='--', lw=0.8, alpha=0.4, zorder=1)
        yl = y1 / 2.5
        rl = np.sqrt(mdot / (4 * np.pi * v * yl))
        if rl > x0 * 1.5:
            if rl < x1 / 3:
                ax.text(rl * 1.15, yl, f'$10^{{{k}}}$', **lab)
        else:
            xl = x0 * 3
            yk = mdot / (4 * np.pi * xl**2 * v)
            if y0 * 4 < yk < y1 / 2.5:
                ax.text(xl, yk, f'$10^{{{k}}}$', ha='center', **lab)
    ax.set(xlim=(x0, x1), ylim=(y0, y1))


def plot_structure(profs, fname, labelfontsize=15, tickfontsize=14, legendfontsize=12):
    # T_d(r) (left) and rho_d(r) (right) for each dust in profs {label: (profiles, colour)}, profiles[0] the maximum
    # likelihood (thick), the rest posterior draws (thin); grey dashed: steady winds at V_WIND
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    fig, (aT, aR) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={'wspace': 0.3})
    for prof, c in profs.values():
        for j, o in enumerate(prof):
            kw = dict(color=c, lw=2, zorder=5) if j == 0 else dict(color=c, lw=0.5, alpha=0.2, zorder=2)
            aT.plot(o['r'], o['td'], **kw)
            aR.plot(o['r'], o['rho'], **kw)
    for a, yl in ((aT, r'$T_d$ (K)'), (aR, r'$\rho_d$ (g cm$^{-3}$)')):
        a.set(xscale='log', yscale='log')
        a.set_xlabel('r (cm)', fontsize=labelfontsize)
        a.set_ylabel(yl, fontsize=labelfontsize)
    aT.set_yticks([10, 20, 50, 100, 200, 500, 1000])
    aT.yaxis.set_major_formatter(ScalarFormatter())
    aT.yaxis.set_minor_formatter(NullFormatter())
    aR.set_ylim(min(p[0]['rho'].min() for p, _ in profs.values()) / 10, None)
    aR.set_xlim(None, R_MAX)
    mdot_lines(aR)
    aT.legend(handles=[plt.Line2D([], [], color=c, lw=2, label=lb) for lb, (_, c) in profs.items()] +
                      [plt.Line2D([], [], color='grey', lw=0.8, alpha=0.6, label='posterior draws')], fontsize=legendfontsize)
    aR.legend(handles=[plt.Line2D([], [], color='grey', ls='--', lw=0.8, alpha=0.6,
                                  label=rf'$\dot{{M}}_d$ ($M_\odot$ yr$^{{-1}}$), $v_w$ = {V_WIND:g} km s$^{{-1}}$')],
              fontsize=legendfontsize, loc='lower left')
    for a in (aT, aR):
        a.tick_params(axis='both', which='both', labelsize=tickfontsize)
    fig.savefig(fname, bbox_inches='tight', dpi=400)


def main():
    rerun = '--rerun' in sys.argv
    phot = load_phot(instruments=['NIRCam', 'MIRI'], name=f'')
    det, ul = ~phot['uplim'], phot['uplim']
    sig = np.hypot(phot['fluxerr'], FLOOR * phot['flux'])

    fits, ns = {}, {}
    for name, (grid, label, c) in GRIDS.items():
        n = ns[name] = fit(grid, phot, rerun)
        p, m, lam, sed = ml_sed(n)
        smp = n.results.samples_equal(rstate=np.random.default_rng(0))     # seeded: reproducible draws and cache
        print(f'\n{name} single shell ({grid}): log Z {n.results.logz[-1]:.2f}, ML chi2 {chi2_radmc(n.phot, m):.1f}')
        print('    ML: ' + ', '.join(f'{k} {v:.4g}' for k, v in p.items()))
        print('    16/50/84: ' + '; '.join(f'{k} ' + '/'.join(f'{q:.4g}' for q in np.percentile(smp[:, i], [16, 50, 84]))
                                          for i, k in enumerate(n.model_fit_params)))
        fits[name] = (p, m, lam, sed, chi2_radmc(n.phot, m))

    # --- plot: SED + ML fits (top), residuals in sigma (bottom)
    legendfontsize = 12
    tickfontsize = 14
    labelfontsize = 15
    fig, (ax, rx) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1], figsize=(6, 5))
    ax.errorbar(phot['wave'][det], phot['flux'][det], yerr=[phot['err_lo'][det], phot['err_hi'][det]],
                fmt='o', mfc='royalblue', mec='black', ms=6, zorder=5, label='NIRCam + MIRI photometry')
    ax.errorbar(phot['wave'][ul], phot['flux'][ul], yerr=0.3 * phot['flux'][ul], uplims=True,
                fmt='_', color='royalblue', ms=8, zorder=5, alpha=0.8)
    for name, (grid, label, c) in GRIDS.items():
        p, m, lam, sed, chi2 = fits[name]
        lb_ = (f'{label}, $\\chi^2$ = {chi2:.1f}')
        ax.plot(lam, sed, color=c, label=lb_, lw=1.5)
        rx.plot(phot['wave'][det], ((phot['flux'] - m) / sig)[det], 'o-', color=c, ms=4)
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
    fig.savefig(HERE / 'single_shell_fit.png', bbox_inches='tight', dpi=400)

    # --- structure of both single shells: maximum likelihood + N_DRAW posterior draws, colours as in the fit plot
    profs = {}
    for name, (grid, label, c) in GRIDS.items():
        n = ns[name]
        smp = n.results.samples_equal(rstate=np.random.default_rng(0))
        idx = np.random.default_rng(1).choice(len(smp), N_DRAW, replace=False)
        profs[label] = (structure(n, [n.results.samples[np.argmax(n.results.logl)]] + list(smp[idx]), rerun, name), c)
    plot_structure(profs, HERE / 'single_shell_structure.png', labelfontsize, tickfontsize, legendfontsize)


if __name__ == '__main__':
    main()
