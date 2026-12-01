'''
Wind + detached shell DUSTY grids (SN 2026sqf).

RADMC-3D finds that a spherical r^-2 wind inside a detached r^-2 shell fits the SN 2026sqf SED as well as the
wedge + shell (2026sqf_tmp/, Oct 2026), and DUSTY reproduces those RADMC models with a tabulated density
(2026sqf_tmp/windshell_dusty_vs_radmc.py). This module builds and interpolates grids of that family, reusing
the DUSTY machinery of rsg_phot.dust (dusty_likelihood, sharded builds, PCHIP interpolation):

    twoshell_likelihood   dusty_likelihood with the wind + shell density (DUSTY density type 5)
    build_grid            sharded, resumable grid over TWOSHELL_GRID_AXES (one DUSTY tau sequence per cell)
    TwoShellGrid          DustyGrid over those axes, for rsg_phot.mcmc_nest.nest
    validate_grid         grid interpolation against direct DUSTY runs

Geometry, in y = r / R_in (R_in where the dust is at T_in): a wind rho ~ y^-s_w from 1 to y_shell / gap, a gap
(gap = 1: none), and a shell rho ~ y^-s_s from y_shell to y_shell Y_shell. f_wind is the wind's share of the
radial tau_V, so each DUSTY tau sequence scales both components together. Teff is fixed per grid.

Run from the repo root, like rsg_phot.dust (cells are sharded in <out>.shards/, so rerunning resumes):
    python -m rsg_phot.dust_twoshell --out data/dusty_grids/2026sqf/twoshell_SilOw_cor15.npz --nproc 20 --save_sed
'''
import os, json, time, argparse
from pathlib import Path
import numpy as np
import astropy.units as u
from astropy.table import QTable
from rsg_phot.dust import (dusty_likelihood, DustyGrid, local_pchip, merge_grids, table_bandpasses, bandpass_tables,
                           bandpasses_from_tables, report_progress, _validate_worker, GRID_OK, GRID_FAILED, GRID_MISSING)
from rsg_phot.dust_mixes import MIXES, builder_kwargs

# DUSTY aborts when eta_min/eta_max < 1e-12 anywhere in the shell; keep a margin
ETA_FLOOR = 1e-11
TWOSHELL_TEFF = 4561.
TWOSHELL_MIN_WIND = 1.2
TWOSHELL_ACCURACY = 0.01
TWOSHELL_GRID_AXES = {'dust_temp': np.array([790.]),
                      'tau': np.round(np.logspace(np.log10(8.), np.log10(32.), 7), 3),
                      'f_wind': np.round(np.geomspace(0.15, 0.75, 7), 3),
                      'y_shell': np.round(np.geomspace(3., 16., 8), 2),
                      'gap': np.round(np.r_[1., 1.15, np.geomspace(1.32, 4., 5)], 2),
                      'Y_shell': np.round(np.geomspace(2.5, 16., 4), 2)}

def windshell_density_profile(f_w, y_s, g, Y_s, s_w=2., s_s=2., edge=0.01, gap_rel=1e-2, npts=500, nedge=60):
    '''
    Tabulated (y, eta) of the wind + detached shell for DUSTY's user-supplied density (input density type 5),
    and the outer radius y_s Y_s. DUSTY normalises eta itself; the relative amplitudes give the wind tau
    fraction f_w (the gap fill adds to neither).

    DUSTY's radial grid (Ygrid) only allows a factor EtaRat = 4 between neighbouring points and at most npY
    points, and hangs on true steps. So both edges are logistic in ln y of width `edge`, and the gap is filled
    at gap_rel x the wind's density at y_w = y_s / g (< 0.5% of the wind's tau for g <= 2.5); the profile is
    continuous in g down to g = 1, where the edges coincide. DUSTY interpolates the table linearly, so it is
    log-spaced (npts) plus nedge points across each edge.
    '''
    if not 0 < f_w < 1:
        raise ValueError('f_w = tau_wind / tau must be in (0, 1)')
    if g < 1 or Y_s <= 1 or y_s/g <= 1:
        raise ValueError('need g >= 1, Y_s > 1 and a wind outer edge y_s/g > 1')
    if npts + 2*nedge > 1000:
        raise ValueError('DUSTY reads at most 1000 density points')
    y_w, y_o = y_s/g, y_s*Y_s
    ledge = lambda c: c*np.exp(np.linspace(-8*edge, 8*edge, nedge))
    y = np.unique(np.concatenate([np.geomspace(1., y_o, npts), ledge(y_w), ledge(y_s)]))
    y = y[(y >= 1) & (y <= y_o)]
    down = 1/(1 + np.exp((np.log(y) - np.log(y_w))/edge))
    up = 1/(1 + np.exp(-(np.log(y) - np.log(y_s))/edge))
    wind, shell = y**-s_w*down, y**-s_s*up
    a_w, a_s = f_w/np.trapezoid(wind, y), (1 - f_w)/np.trapezoid(shell, y)
    eta = a_w*wind + a_s*shell
    eta = np.maximum(eta, gap_rel*a_w*y_w**-s_w*(y <= y_s))
    eta = np.maximum(eta/eta.max(), ETA_FLOOR)
    return y, eta, y_o

class twoshell_likelihood(dusty_likelihood):
    '''
    dusty_likelihood for the wind + detached shell (see windshell_density_profile). Parameters (theta), in
    order of param_names, minus fixed ones: logl, temp, dust_temp, tau and the geometry f_wind, y_shell, gap,
    Y_shell. powers = (s_w, s_s) are the density powers of wind and shell. Other keywords as dusty_likelihood
    (dust, photosphere, workdir, ...).
    '''
    GEOMETRY = ['f_wind', 'y_shell', 'gap', 'Y_shell']
    GRID_AXES = tuple(TWOSHELL_GRID_AXES)
    DEFAULT_AXES = TWOSHELL_GRID_AXES          # build_grid defaults
    DENSITY = 'windshell'                      # meta['density'], which load_grid dispatches on

    @classmethod
    def cell_axes(cls):
        # the axes that index grid cells (one DUSTY run each); tau is the sequence inside a cell
        return tuple(k for k in cls.GRID_AXES if k != 'tau')

    def profile(self, p):
        # (y, eta, y_out) density table at the geometry parameters in p
        return windshell_density_profile(p['f_wind'], p['y_shell'], p['gap'], p['Y_shell'], *self.powers,
                                         edge=self.edge, gap_rel=self.gap_rel)

    def profile_header(self, p):
        # comment line of the density table file
        return (f'wind rho ~ y^-{self.powers[0]:g} to y = {p["y_shell"]/p["gap"]:.6g} (tau fraction {p["f_wind"]}), '
                f'shell rho ~ y^-{self.powers[1]:g} from {p["y_shell"]} to {p["y_shell"]*p["Y_shell"]:.6g}')

    def check_axes(self, axes):
        if (axes['f_wind'] <= 0).any() or (axes['f_wind'] >= 1).any() or (axes['gap'] < 1).any() or (axes['Y_shell'] <= 1).any():
            raise ValueError('need 0 < f_wind < 1, gap >= 1 and Y_shell > 1')

    def valid_cell(self, vals):
        # cells kept in build_grid: the wind must end beyond min_wind R_in
        return vals['y_shell'] / vals['gap'] >= self.min_wind

    def __init__(self, powers=(2., 2.), edge=0.01, gap_rel=1e-2, fixed=None, accuracy=TWOSHELL_ACCURACY, **kwargs):
        super().__init__(density='powerlaw', shell_thickness=None, accuracy=accuracy, **kwargs)
        self.density = self.DENSITY
        self.powers = tuple(float(s) for s in powers)
        self.edge, self.gap_rel = edge, gap_rel
        self.param_names = self.PARAM_NAMES[:-1] + self.GEOMETRY
        self.fixed = {}
        for k, v in (fixed or {}).items():
            if k not in self.param_names:
                raise ValueError(f'Unknown parameter {k}, must be one of {self.param_names}')
            self.fixed[k] = v.value if isinstance(v, u.Quantity) else v
        self.free_params = [p for p in self.param_names if p not in self.fixed]

    def setup_dusty_single(self, inp_file, p):
        # the density table goes next to the input file, in the DUSTY working directory
        y, eta, _ = self.profile(p)
        p['eta_file'] = os.path.join(os.path.dirname(inp_file), 'model.eta')
        # FileMSG in dustyV2.f reads file names into a CHARACTER*230
        if len(p['eta_file']) >= 230:
            raise ValueError(f'Path to {p["eta_file"]} is too long for DUSTY (>= 230 characters)')
        with open(p['eta_file'], 'w') as f:
            f.write(f'# {self.profile_header(p)}\n#   y   eta (relative)\n#\n')
            np.savetxt(f, np.c_[y, eta], fmt='%.8e')
        super().setup_dusty_single(inp_file, p)

    def dusty_density_block(self, p):
        # input density type 5 reads a (y, eta) table from file; DUSTY takes Y from its last row
        return f'     3) Density Distribution\n        - density type = 5\n            {p["eta_file"]}\n\n'

    def config_meta(self):
        meta = super().config_meta()
        meta.pop('density_power', None)
        meta.update(density='windshell', powers=self.powers, edge=self.edge, gap_rel=self.gap_rel, eta_floor=ETA_FLOOR,
                    density_law=f'wind rho ~ r^-{self.powers[0]:g} from R_in to y_shell/gap R_in, gap (filled at gap_rel x '
                                f'the wind edge density), shell rho ~ r^-{self.powers[1]:g} from y_shell to y_shell*Y_shell R_in; '
                                f'logistic edges of width {self.edge} in ln r; f_wind = wind share of radial tau_V')
        return meta

    def grid_meta(self):
        return self.config_meta()

    def grid_cell(self, temp, taus, bandpasses, save_sed=False, **cell):
        # one DUSTY tau sequence at fixed temp and cell values (dust_temp and the geometry, by name); see
        # dusty_likelihood.grid_cell
        return self.sequence_cell({'logl': self.GRID_LOGL, 'temp': temp, **cell}, taus, bandpasses, save_sed)

    def build_grid(self, outfile, bandpasses, temp=TWOSHELL_TEFF, axes=None, nproc=1, save_sed=False, assemble=True,
                   retry_failed=False, min_wind=TWOSHELL_MIN_WIND):
        '''
        Build a rectangular grid over GRID_AXES at Teff = temp, as dusty_likelihood.build_grid: every cell of the
        non-tau axes is one DUSTY run over all taus at L = 1e4 Lsun, written to its own shard in <outfile>.shards/
        (so an interrupted run resumes) and merged into outfile by assemble_grid. Axes missing from `axes` take
        the TWOSHELL_GRID_AXES values. Cells with y_shell / gap < min_wind (the wind's outer edge, in R_in) are
        skipped and stay GRID_MISSING. Shards are named by their cell-axis values, so rerunning with extra values on
        any axis but tau (same Teff, bands and setup) extends the grid and runs only the new cells; index-named
        shards of older grids still resume, with unchanged axes only.
        '''
        axes = {k: np.unique(np.asarray((axes or {}).get(k, self.DEFAULT_AXES[k]), dtype=float)) for k in self.GRID_AXES}
        if len(axes['tau']) < 2:
            raise ValueError('A DUSTY tau sequence needs at least two optical depths')
        self.check_axes(axes)
        self.min_wind = min_wind
        if min_wind <= 1:
            raise ValueError('min_wind must exceed 1 (the wind must reach beyond R_in)')
        lo, hi = self.rsg_temp.value.min(), self.rsg_temp.value.max()
        if not lo <= temp <= hi:
            raise ValueError(f'temp must lie within the {self.modeltype} grid ({lo}-{hi} K)')

        shard_dir = Path(str(outfile) + '.shards')
        shard_dir.mkdir(parents=True, exist_ok=True)
        config = {'axes': {k: v.tolist() for k, v in axes.items()}, 'temp': float(temp),
                  'bands': list(bandpasses), 'save_sed': save_sed, 'dist_mpc': self.dist.to(u.Mpc).value,
                  'logl': self.GRID_LOGL, 'min_wind': float(min_wind), 'meta': self.grid_meta(), 'grid_axes': list(self.GRID_AXES),
                  'dusty_path': self.dusty_basedir, 'npL': len(self.read_lambda_grid())}
        config = json.loads(json.dumps(config, default=float))
        config_file = shard_dir / 'config.json'
        ca = self.cell_axes()
        legacy = any(shard_dir.glob('cell_[0-9][0-9][0-9]_*.npz'))
        if config_file.exists():
            old = json.loads(config_file.read_text())
            if old != config:
                # value-named shards (shard_value_name): the cell axes may change (extend the grid), the rest must match
                strip = lambda c: {**c, 'axes': {k: v for k, v in c['axes'].items() if k not in ca}}
                if legacy or strip(old) != strip(config):
                    raise ValueError(f'{shard_dir} holds shards of a different grid (or index-named shards, which cannot be '
                                     'extended); use another outfile or remove the directory')
                print(f'extending {shard_dir}: ' + ', '.join(f'{k} {len(old["axes"][k])} -> {len(config["axes"][k])} values'
                                                             for k in ca if old['axes'][k] != config['axes'][k]), flush=True)
                config_file.write_text(json.dumps(config, indent=1))
        else:
            config_file.write_text(json.dumps(config, indent=1))

        cells = [tuple(c) for c in np.ndindex(*[len(axes[k]) for k in ca])
                 if self.valid_cell({k: axes[k][i] for k, i in zip(ca, c)})]
        name = (lambda c: shard_name(c)) if legacy else (lambda c: shard_value_name(axes, ca, c))
        def done(c):
            fl_ = shard_dir / name(c)
            return fl_.exists() and not (retry_failed and str(np.load(fl_)['msg']))
        todo = [c for c in cells if not done(c)]
        print(f'{len(cells)} cells ({len(cells)*len(axes["tau"])} models); {len(todo)} still to run')

        # bandpasses go to the workers as plain arrays (see dusty_likelihood.build_grid)
        args = (self, bandpass_tables(bandpasses), axes, float(temp), save_sed, str(shard_dir), legacy)
        t0 = time.time()
        if nproc > 1:
            import multiprocessing as mp
            with mp.get_context('spawn').Pool(nproc, initializer=_grid_worker_init, initargs=args) as pool:
                for n, msg in enumerate(pool.imap_unordered(_grid_worker, todo), 1):
                    report_progress(n, len(todo), t0, msg)
        else:
            _grid_worker_init(*args)
            for n, cell in enumerate(todo, 1):
                report_progress(n, len(todo), t0, _grid_worker(cell))

        if assemble:
            return assemble_grid(outfile)

# the axes that index cells of the wind + shell grid (twoshell_likelihood.cell_axes)
CELL_AXES = tuple(k for k in TWOSHELL_GRID_AXES if k != 'tau')

def shard_name(cell):
    # index-named shard (grids built before value-named shards)
    return 'cell_' + '_'.join(f'{i:03d}' for i in cell) + '.npz'

def shard_value_name(axes, cell_axes, cell):
    # value-named shard of cell (indices along cell_axes): independent of the other axis values, so grids can be extended
    return 'cell_' + '_'.join(f'{k}{axes[k][i]:.6g}' for k, i in zip(cell_axes, cell)) + '.npz'

# state of a grid worker process, set once by _grid_worker_init
_GRID_WORKER = {}

def _grid_worker_init(builder, tables, axes, temp, save_sed, shard_dir, legacy=False):
    _GRID_WORKER.update(builder=builder, axes=axes, temp=temp, save_sed=save_sed, shard_dir=Path(shard_dir),
                        bandpasses=bandpasses_from_tables(tables), legacy=legacy)

def _grid_worker(cell):
    w = _GRID_WORKER
    ca = w['builder'].cell_axes()
    vals = {k: w['axes'][k][i] for k, i in zip(ca, cell)}
    out = w['builder'].grid_cell(w['temp'], taus=w['axes']['tau'], bandpasses=w['bandpasses'], save_sed=w['save_sed'], **vals)
    # write atomically, so a killed run never leaves a truncated shard
    fname = shard_name(cell) if w['legacy'] else shard_value_name(w['axes'], ca, cell)
    tmp = w['shard_dir'] / ('tmp_' + fname)
    np.savez(tmp, **out)
    os.replace(tmp, w['shard_dir'] / fname)
    if out['msg']:
        return f'cell {cell} failed: {out["msg"].splitlines()[0][:150]}'
    nbad = int((~out['ok']).sum())
    return f'cell {cell}: {nbad} of {len(out["ok"])} models failed' if nbad else ''

def assemble_grid(outfile):
    '''
    Merge the shards in <outfile>.shards/ into one .npz grid file, as rsg_phot.dust.assemble_grid: the axes,
    'phot' (uJy at dist_mpc, L = 1e4 Lsun; shape dust_temp x tau x f_wind x y_shell x gap x Y_shell x band),
    'r1' (cm, for 1e4 Lsun), 'err' (%), 'td_y' (K), 'warn', 'status' (GRID_OK / GRID_FAILED / GRID_MISSING),
    optionally 'sed' / 'sed_lambda', and the metadata as a JSON string.
    '''
    shard_dir = Path(str(outfile) + '.shards')
    config = json.loads((shard_dir / 'config.json').read_text())
    axes = {k: np.asarray(v) for k, v in config['axes'].items()}
    grid_axes = tuple(config.get('grid_axes', TwoShellGrid.AXES))
    cell_axes = tuple(k for k in grid_axes if k != 'tau')
    shape = tuple(len(axes[k]) for k in grid_axes)
    itau = grid_axes.index('tau')
    phot = np.full(shape + (len(config['bands']),), np.nan)
    arrs = {k: np.full(shape, np.nan) for k in ['r1', 'err', 'td_y']}
    warn = np.zeros(shape, bool)
    status = np.full(shape, GRID_MISSING, dtype=np.int8)
    runtime, seds = 0.0, None
    for cell in np.ndindex(*[len(axes[k]) for k in cell_axes]):
        fl_ = shard_dir / shard_value_name(axes, cell_axes, cell)
        if not fl_.exists():
            fl_ = shard_dir / shard_name(cell)                              # index-named (older grids)
        if not fl_.exists():
            continue
        idx = tuple(cell[:itau]) + (slice(None),) + tuple(cell[itau:])
        d = np.load(fl_)
        phot[idx] = d['phot']
        for k in arrs:
            arrs[k][idx] = d[k]
        warn[idx] = d['warn']
        status[idx] = np.where(d['ok'], GRID_OK, GRID_FAILED)
        runtime += float(d['runtime'])
        if 'sed' in d:
            if seds is None:
                sed_lambda = d['sed_lambda']
                seds = np.full(shape + (len(sed_lambda),), np.nan, dtype=np.float32)
            seds[idx] = d['sed']

    meta = dict(config)
    meta.update({'units': {'phot': 'uJy at dist_mpc for L = 1e4 Lsun', 'r1': 'cm for L = 1e4 Lsun', 'err': 'percent', 'td_y': 'K'},
                 'n_ok': int((status == GRID_OK).sum()), 'n_failed': int((status == GRID_FAILED).sum()),
                 'n_missing': int((status == GRID_MISSING).sum()), 'cpu_hours': runtime / 3600})
    out = dict(phot=phot, warn=warn, status=status, meta=json.dumps(meta), **arrs, **{k: axes[k] for k in grid_axes})
    if seds is not None:
        out.update(sed=seds, sed_lambda=sed_lambda)
    np.savez(outfile, **out)
    print(f'{outfile}: {meta["n_ok"]} models ok, {meta["n_failed"]} failed, {meta["n_missing"]} missing; '
          f'{meta["cpu_hours"]:.1f} CPU hours')
    return outfile

class TwoShellGrid(DustyGrid):
    '''
    DustyGrid (tensor-product PCHIP of log flux and log r1, analytic in log L) over the wind + shell axes
    (dust_temp, tau, f_wind, y_shell, gap, Y_shell) at the grid's fixed Teff (meta['temp']). The methods take
    the axes in that order, after logl where there is one.
    '''
    AXES = twoshell_likelihood.GRID_AXES
    LOG_AXES = ('tau', 'f_wind', 'y_shell', 'gap', 'Y_shell')

    def interp(self, *params):
        '''log10 flux (uJy at self.dist, L = 1e4 Lsun) per band, shape (..., nband), and log10 r1 (cm); NaN outside'''
        x = np.broadcast_arrays(*[self.coord(k, v) for k, v in zip(self.AXES, params)])
        shape = x[0].shape
        pts = np.stack([x[i].ravel() for i in self._free], axis=-1)
        vals = self._interp(pts)
        vals[~(self._interp_bad(pts) < 1e-9)] = np.nan
        if self.method == 'pchip':
            inside = np.all((pts >= self._lo) & (pts <= self._hi), axis=1)
            if inside.any():
                vp = local_pchip(self._coords, self._values, pts[inside])
                vals[inside] = np.where(np.isfinite(vp), vp, vals[inside])
        for i, c in self._fixed.items():
            vals[~np.isclose(x[i].ravel(), c)] = np.nan
        vals = vals.reshape(shape + (vals.shape[-1],))
        return vals[..., :-1], vals[..., -1]

    def phot(self, logl, *params, dist=None):
        '''Synthetic photometry (uJy), shape (..., nband), at 10**logl Lsun and dist (default the grid's)'''
        logf, _ = self.interp(*params)
        logl = np.where(self.in_logl_range(logl), logl, np.nan)
        scale = 10**(logl - self.meta['logl'])
        if dist is not None:
            scale = scale * (self.dist / dist).decompose().value**2
        return 10**logf * np.asarray(scale)[..., None]

    def r1(self, *params):
        '''Inner radius (cm) for L = 1e4 Lsun'''
        return 10**self.interp(*params)[1]

    def r_in(self, logl, *params):
        '''Inner radius (cm) at luminosity 10**logl: r1 sqrt(L / 1e4 Lsun)'''
        logl = np.where(self.in_logl_range(logl), logl, np.nan)
        return self.r1(*params) * np.sqrt(10**(logl - self.meta['logl']))

def load_grid(gridfile, **kwargs):
    # DustyGrid, TwoShellGrid or a dust_flexmdot grid, by the density law in the grid metadata
    density = json.loads(str(np.load(gridfile)['meta']))['meta'].get('density')
    if density == 'windshell':
        return TwoShellGrid(gridfile, **kwargs)
    if str(density).startswith('flexmdot'):
        from rsg_phot.dust_flexmdot import FLEX_GRIDS
        return FLEX_GRIDS[density](gridfile, **kwargs)
    return DustyGrid(gridfile, **kwargs)

def validate_grid(builder, grid, bandpasses, points, nproc=1):
    '''
    Grid interpolation against direct DUSTY runs at points (N, 6) of (dust_temp, tau, f_wind, y_shell, gap,
    Y_shell), as rsg_phot.dust.validate_grid. Returns a QTable with the parameters, dmag per band (grid minus
    DUSTY) and the r1 ratio. builder must have the grid's configuration.
    '''
    if list(bandpasses) != grid.bands:
        raise ValueError(f'bandpasses must match the grid bands {grid.bands}')
    if json.loads(json.dumps(builder.grid_meta(), default=float)) != grid.meta['meta']:
        print('Warning: the builder configuration differs from the grid metadata')
    points = np.atleast_2d(points)
    tables = bandpass_tables(bandpasses)
    tasks = [(builder, dict(logl=grid.meta['logl'], temp=grid.meta['temp'], **dict(zip(grid.AXES, x))), tables) for x in points]
    if nproc > 1:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(nproc) as pool:
            results = pool.map(_validate_worker, tasks)
    else:
        results = [_validate_worker(t) for t in tasks]

    logf_grid, logr1_grid = grid.interp(*points.T)
    tb = QTable({k: col for k, col in zip(grid.AXES, points.T)})
    dmag = np.full((len(points), len(grid.bands)), np.nan)
    r1_ratio = np.full(len(points), np.nan)
    msgs = []
    for i, (res, msg) in enumerate(results):
        msgs.append(msg)
        if res is None:
            continue
        f_dusty, r1 = res
        dmag[i] = -2.5 * (logf_grid[i] - np.log10(f_dusty))
        r1_ratio[i] = 10**logr1_grid[i] / r1
    for j, b in enumerate(grid.bands):
        tb[f'dmag_{b}'] = dmag[:, j]
    tb['r1_ratio'] = r1_ratio
    tb['msg'] = msgs
    return tb

def create_parser():
    parser = argparse.ArgumentParser(description='Build the wind + detached shell DUSTY grid (twoshell_likelihood.build_grid) '
                                     'for SN 2026sqf. Paths are relative to the repo root.')
    parser.add_argument('--mix', type=str, default='silicate', choices=list(MIXES),
                        help='Photosphere + dust preset from dust_mixes.py (carbon: COMARCS + amC/SiC; silicate: MARCS + Sil-Ow/corundum; '
                             'amC: MARCS + pure amC, with its own twoshell axes and Teff)')
    parser.add_argument('--out', type=str, default=None,
                        help='Grid file (default data/dusty_grid/twoshell_grid_<mix tag>_ism.npz); cells are sharded in '
                             '<out>.shards/, so rerunning resumes an interrupted build')
    parser.add_argument('--phot', type=str, default='data/dolphot/sn2026sqf/sn2026sqf_photometry_new_ujy.txt',
                        help='Photometry table whose filter and instrument columns set the grid bands')
    parser.add_argument('--dist', type=float, default=19.0, help='Distance (Mpc)')
    parser.add_argument('--teff', type=float, default=None, help=f'Photospheric Teff (K), fixed for the grid (default the --mix '
                        f'twoshell_teff; else {TWOSHELL_TEFF:g} for silicate, the silicate single-shell ML, or the --mix teff)')
    parser.add_argument('--logz', type=float, default=None, help='Photosphere log metallicity (default the --mix value)')
    parser.add_argument('--c_o', type=float, default=None, help='COMARCS C/O (default the --mix value)')
    parser.add_argument('--mass', type=float, default=None, help='COMARCS mass (Msun; default the --mix value)')
    parser.add_argument('--modeldir', type=str, default=None, help='Model directory for DUSTY input spectra (default the --mix photosphere)')
    parser.add_argument('--outdir', type=str, default='data/dusty_grid', help='Output directory for input spectra')
    parser.add_argument('--size', type=float, nargs=3, default=None, metavar=('Q', 'AMIN', 'A'),
                        help='Size distribution of the --mix type (KMH for both presets): power q, amin and amax (MRN) or the '
                             'exponential scale a0 (KMH), in um; default the --mix value')
    parser.add_argument('--powers', type=float, nargs=2, default=[2., 2.], metavar=('S_WIND', 'S_SHELL'),
                        help='Density powers of the wind and the shell (rho ~ r^-s)')
    for k, name in [('dust_temp', 'tin'), ('tau', 'tau'), ('f_wind', 'f_wind'), ('y_shell', 'y_shell'), ('gap', 'gap'),
                    ('Y_shell', 'Y_shell')]:
        parser.add_argument(f'--{name}', type=float, nargs='+', default=None,
                            help=f'{k} axis (default the --mix twoshell_axes, else {TWOSHELL_GRID_AXES[k].tolist()})')
    parser.add_argument('--accuracy', type=float, default=TWOSHELL_ACCURACY,
                        help='DUSTY flux-conservation accuracy (0.05 doubles the numerical noise along the geometry axes)')
    parser.add_argument('--min_wind', type=float, default=TWOSHELL_MIN_WIND,
                        help='Skip cells whose wind ends inside this radius (y_shell / gap, in R_in)')
    parser.add_argument('--nproc', type=int, default=10, help='Parallel DUSTY processes')
    parser.add_argument('--retry_failed', default=False, action='store_true', help='Rerun cells whose DUSTY run failed as a whole')
    parser.add_argument('--merge', type=str, nargs='+', default=None, metavar='NPZ',
                        help='Instead of building, merge these assembled grids (differing only in their --merge_axis nodes) into --out')
    parser.add_argument('--merge_axis', type=str, default='dust_temp', choices=list(TWOSHELL_GRID_AXES), help='Axis to merge along')
    parser.add_argument('--save_sed', default=False, action='store_true',
                        help='Also store the full DUSTY spectrum of every model (fnu in uJy at --dist for 1e4 Lsun)')
    parser.add_argument('--workdir', type=str, default='data/dusty_grid/work_twoshell',
                        help='DUSTY working directories (keep the path short: DUSTY has fixed-length file names)')
    return parser

if __name__ == '__main__':
    args = create_parser().parse_args()
    args.out = args.out or f'data/dusty_grid/twoshell_grid_{MIXES[args.mix]["tag"]}_ism.npz'
    preset = MIXES[args.mix]
    if args.teff is None:
        args.teff = preset.get('twoshell_teff', TWOSHELL_TEFF if args.mix == 'silicate' else preset['teff'])
    if args.merge:
        merge_grids(args.merge, args.out, axis=args.merge_axis, grid_axes=TwoShellGrid.AXES)
    else:
        a3 = 'a0' if MIXES[args.mix]['size_dist'] == 'kmh' else 'amax'
        size = None if args.size is None else dict(zip(('q', 'amin', a3), args.size))
        builder = twoshell_likelihood(dist=args.dist*u.Mpc, powers=args.powers, outdir=args.outdir, workdir=args.workdir, accuracy=args.accuracy,
                                      **builder_kwargs(args.mix, modeldir=args.modeldir, logz=args.logz, mass=args.mass,
                                                       c_o=args.c_o, size_par=size))
        default_axes = dict(TWOSHELL_GRID_AXES, **preset.get('twoshell_axes', {}))
        axes = {k: default_axes[k] if v is None else np.asarray(v)
                for k, v in zip(twoshell_likelihood.GRID_AXES, [args.tin, args.tau, args.f_wind, args.y_shell, args.gap, args.Y_shell])}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        print(f'mix {args.mix}: {builder.grid_meta()}', flush=True)
        print(f'Teff {args.teff:g} | ' + ' | '.join(f'{k}: {np.round(v, 5).tolist()}' for k, v in axes.items()), flush=True)
        builder.build_grid(args.out, table_bandpasses(args.phot), temp=args.teff, axes=axes, nproc=args.nproc,
                           retry_failed=args.retry_failed, save_sed=args.save_sed, min_wind=args.min_wind)
