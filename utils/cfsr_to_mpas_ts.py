#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Interpolate CFSR temperature/salinity to an MPAS-Ocean restart grid.

This utility performs:
1. Horizontal interpolation from CFSR lat/lon to MPAS cell centers
2. Vertical interpolation from CFSR depth levels to MPAS vertical levels
3. Linear extrapolation below deepest CFSR levels where MPAS is deeper
4. Safety checks for temperature and salinity bounds
5. Patching of an MPAS restart file's temperature/salinity fields

Notes
-----
- GRIB2 support requires ``cfgrib`` and ecCodes.
- MPAS lon/lat are expected in radians (standard MPAS restart convention).
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Iterable, Tuple

ArrayLike = Any
DatasetLike = Any

np = None
xr = None
RegularGridInterpolator = None
distance_transform_edt = None


def _import_dependencies(require_cfgrib: bool) -> None:
    global np, xr, RegularGridInterpolator, distance_transform_edt

    try:
        import numpy as _np
    except ImportError as exc:
        raise ImportError(
            'numpy is required. Install with: pip install numpy'
        ) from exc

    try:
        import xarray as _xr
    except ImportError as exc:
        raise ImportError(
            'xarray is required. Install with: pip install xarray netcdf4'
        ) from exc

    try:
        from scipy.interpolate import RegularGridInterpolator as _rgi
        from scipy.ndimage import distance_transform_edt as _edt
    except ImportError as exc:
        raise ImportError(
            'scipy is required. Install with: pip install scipy'
        ) from exc

    if require_cfgrib:
        try:
            import cfgrib  # noqa: F401
        except ImportError as exc:
            msg = (
                'Reading GRIB2 requires cfgrib + ecCodes. '
                'Install with: pip install cfgrib and ensure '
                'ecCodes is available.'
            )
            raise ImportError(msg) from exc

    np = _np
    xr = _xr
    RegularGridInterpolator = _rgi
    distance_transform_edt = _edt


def _guess_name(
    candidates: Iterable[str],
    available: Iterable[str],
    label: str,
) -> str:
    available_set = set(available)
    for name in candidates:
        if name in available_set:
            return name
    joined = ', '.join(sorted(available_set))
    raise ValueError(f'Could not infer {label}. Available names: {joined}')


def _normalize_lon(lon_deg: ArrayLike, to_360: bool) -> ArrayLike:
    if to_360:
        return np.mod(lon_deg, 360.0)
    lon = np.mod(lon_deg + 180.0, 360.0) - 180.0
    lon[lon == -180.0] = 180.0
    return lon


def _as_2d_lon_lat(
    lon: ArrayLike, lat: ArrayLike
) -> Tuple[ArrayLike, ArrayLike]:
    if lon.ndim == 1 and lat.ndim == 1:
        lon2d, lat2d = np.meshgrid(lon, lat)
        return lon2d, lat2d
    if lon.ndim == 2 and lat.ndim == 2:
        return lon, lat
    raise ValueError('lon/lat must both be 1D or both be 2D.')


def _build_cfsr_url(year: int, month: int) -> tuple:
    """Return (url, local_filename) for CFSR or CFSRv2 ocean T/S data.

    Always fetches day-1 at 00Z for the given year/month.
    CFSR (1979-2010) from the NCEI object store; CFSRv2 (2011+) from NCEI data.
    """
    yyyymm = f'{year:04d}{month:02d}'
    yyyymmdd = f'{yyyymm}01'

    if year <= 2010:
        fname = f'ocnh01.gdas.{yyyymmdd}00.grb2'
        url = (
            f'https://www.ncei.noaa.gov/oa/prod-cfs-reanalysis/'
            f'6-hourly-ocean/{year:04d}/{yyyymm}/{yyyymmdd}/{fname}'
        )
    else:
        fname = 'cdas1.t00z.ocngrbh01.grib2'
        url = (
            f'https://www.ncei.noaa.gov/data/climate-forecast-system/'
            f'access/operational-analysis/6-hourly-ocean/'
            f'{year:04d}/{yyyymm}/{yyyymmdd}/{fname}'
        )
        # Make local name unique per date.
        fname = f'cdas1.t00z.ocngrbh01.{yyyymmdd}.grib2'

    return url, fname


def _download_cfsr(url: str, dest_path: str, force: bool = False) -> str:
    """Download a CFSR file from *url* to *dest_path*.

    Skips the download if *dest_path* already exists (unless *force*).
    Returns the path to the local file.
    """
    if os.path.isfile(dest_path) and not force:
        print(f'Using existing file: {dest_path}')
        return dest_path

    print(f'Downloading {url} ...')
    try:
        urllib.request.urlretrieve(url, dest_path)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f'Failed to download CFSR data: HTTP {exc.code} for {url}'
        ) from exc
    except urllib.error.URLError as exc:
        msg = f'Failed to download CFSR data from {url}: {exc.reason}'
        raise RuntimeError(msg) from exc

    size_mb = os.path.getsize(dest_path) / 1e6
    print(f'Downloaded {dest_path} ({size_mb:.1f} MB)')
    return dest_path


def _open_cfsr_dataset(path: str) -> DatasetLike:
    ext = os.path.splitext(path)[1].lower()
    is_grib = ext in ['.grb2', '.grb', '.grib2', '.grib']

    if is_grib:
        return xr.open_dataset(
            path,
            engine='cfgrib',
            backend_kwargs={
                'filter_by_keys': {'typeOfLevel': 'depthBelowSea'}
            },
        )

    return xr.open_dataset(path)


def _convert_source_units(
    data: ArrayLike, units: str | None, field_kind: str
) -> ArrayLike:
    units = '' if units is None else units.strip().lower()

    if field_kind == 'temperature':
        if units in ['k', 'kelvin']:
            return data - 273.15
        if units in [
            'degc', 'c', 'celsius', 'degree_celsius', 'degrees_celsius'
        ]:
            return data
        return data

    if field_kind == 'salinity':
        if units in ['kg kg**-1', 'kg/kg', 'kg kg-1']:
            return data * 1000.0
        if units in ['psu', 'g kg**-1', 'g/kg']:
            return data
        return data

    return data


def _prepare_source_3d(
    ds: DatasetLike,
    var_name: str,
    depth_name: str,
    lat_name: str,
    lon_name: str,
    time_index: int,
    field_kind: str,
) -> Tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike]:
    if var_name not in ds:
        msg = f'Variable {var_name!r} not found in source dataset.'
        raise ValueError(msg)

    var = ds[var_name]

    if depth_name not in var.dims:
        msg = (
            f'Variable {var_name!r} does not include depth dimension'
            f' {depth_name!r}. Variable dims: {var.dims}'
        )
        raise ValueError(msg)

    if lat_name not in var.dims or lon_name not in var.dims:
        msg = (
            f'Variable {var_name!r} must include {lat_name!r} and'
            f' {lon_name!r}. Variable dims: {var.dims}'
        )
        raise ValueError(msg)

    # If a time-like dimension exists, select one snapshot.
    for tdim in ['time', 'Time', 'valid_time', 'initial_time0_hours']:
        if tdim in var.dims:
            if time_index >= var.sizes[tdim]:
                msg = (
                    f'time_index={time_index} out of range for {tdim}'
                    f' size={var.sizes[tdim]}'
                )
                raise ValueError(msg)
            var = var.isel({tdim: time_index})
            break

    var = var.transpose(depth_name, lat_name, lon_name)

    depth = ds[depth_name].values.astype(float)
    lat = ds[lat_name].values.astype(float)
    lon = ds[lon_name].values.astype(float)
    data = var.values.astype(float)
    data = _convert_source_units(data, var.attrs.get('units'), field_kind)

    if depth.ndim != 1:
        msg = f'Source depth coordinate {depth_name!r} must be 1D.'
        raise ValueError(msg)

    if lat.ndim != 1 or lon.ndim != 1:
        msg = 'Source lat/lon must be 1D for this utility.'
        raise ValueError(msg)

    if np.any(np.isnan(depth)):
        raise ValueError('Source depth contains NaNs.')

    # Ensure increasing depth for interpolation.
    if np.any(np.diff(depth) <= 0.0):
        order = np.argsort(depth)
        depth = depth[order]
        data = data[order, :, :]

    return depth, lat, lon, data


def _horizontal_interpolate_levels(
    src_depth: ArrayLike,
    src_lat: ArrayLike,
    src_lon: ArrayLike,
    src_data: ArrayLike,
    tgt_lat: ArrayLike,
    tgt_lon: ArrayLike,
) -> ArrayLike:
    n_levels = src_depth.size
    n_cells = tgt_lat.size

    # Match source lon convention.
    use_360 = src_lon.min() >= 0.0
    src_lon_wrapped = _normalize_lon(src_lon, to_360=use_360)
    tgt_lon_wrapped = _normalize_lon(tgt_lon, to_360=use_360)

    # Sort lon and extend cyclic seam for stable interpolation near 0/360.
    lon_order = np.argsort(src_lon_wrapped)
    src_lon_sorted = src_lon_wrapped[lon_order]

    src_lat_sorted = src_lat
    lat_order = np.argsort(src_lat_sorted)
    src_lat_sorted = src_lat_sorted[lat_order]

    out = np.full((n_levels, n_cells), np.nan, dtype=float)
    pts = np.column_stack([tgt_lat, tgt_lon_wrapped])

    lon_extended = np.concatenate(
        [src_lon_sorted, [src_lon_sorted[0] + 360.0]]
    )

    for k in range(n_levels):
        slab = src_data[k, :, :]
        slab = slab[lat_order, :][:, lon_order]

        # Fill NaN (land/masked) with nearest valid ocean value so that
        # coastal MPAS cells get complete depth profiles instead of NaN.
        nan_mask = np.isnan(slab)
        if nan_mask.any() and not nan_mask.all():
            ind = distance_transform_edt(
                nan_mask, return_distances=False, return_indices=True
            )
            slab = slab[tuple(ind)]

        slab_extended = np.concatenate([slab, slab[:, :1]], axis=1)

        interp = RegularGridInterpolator(
            (src_lat_sorted, lon_extended),
            slab_extended,
            method='linear',
            bounds_error=False,
            fill_value=np.nan,
        )
        out[k, :] = interp(pts)

    return out


def _compute_target_depths(
    ds_mpas: DatasetLike, target_depth_name: str | None
) -> ArrayLike:
    if target_depth_name is not None:
        if target_depth_name not in ds_mpas:
            msg = (
                f'Target depth variable {target_depth_name!r} not found'
                ' in MPAS file.'
            )
            raise ValueError(msg)
        z = ds_mpas[target_depth_name].values.astype(float)
        if z.ndim != 1:
            msg = (
                f'Target depth variable {target_depth_name!r} must be 1D.'
            )
            raise ValueError(msg)
        return z

    if 'refZMid' in ds_mpas:
        z = ds_mpas['refZMid'].values.astype(float)
        if z.ndim == 1:
            return z

    if 'refBottomDepth' in ds_mpas:
        bottom = ds_mpas['refBottomDepth'].values.astype(float)
        if bottom.ndim != 1:
            raise ValueError('refBottomDepth must be 1D.')
        top = np.concatenate(([0.0], bottom[:-1]))
        return 0.5 * (top + bottom)

    msg = (
        'Could not infer MPAS target depth levels'
        ' (tried refZMid and refBottomDepth).'
    )
    raise ValueError(msg)


def _read_max_level_cell(ds_mpas: DatasetLike, var_name: str) -> ArrayLike:
    if var_name not in ds_mpas:
        msg = f'MPAS max-level variable {var_name!r} not found.'
        raise ValueError(msg)

    ml = ds_mpas[var_name].values
    if ml.ndim == 2:
        # Typical restart has Time x nCells.
        ml = ml[0, :]
    elif ml.ndim != 1:
        msg = f'{var_name!r} must be 1D or 2D (Time, nCells).'
        raise ValueError(msg)

    ml = ml.astype(int)

    # Handle either 0-based or 1-based indexing.
    if np.nanmin(ml) >= 1:
        ml = ml - 1

    return ml


def _vertical_interpolate_and_extrapolate(
    src_depth: ArrayLike,
    field_horiz: ArrayLike,
    tgt_depth: ArrayLike,
    max_level_cell: ArrayLike,
    vmin: float,
    vmax: float,
) -> Tuple[ArrayLike, ArrayLike, int]:
    n_cells = field_horiz.shape[1]
    n_vert = tgt_depth.size

    out = np.full((n_cells, n_vert), np.nan, dtype=float)
    write_mask = np.zeros((n_cells, n_vert), dtype=bool)
    limited_count = 0

    for i_cell in range(n_cells):
        kmax = int(max_level_cell[i_cell])
        if kmax < 0:
            continue
        kmax = min(kmax, n_vert - 1)

        profile = field_horiz[:, i_cell]
        finite = np.isfinite(profile)
        if finite.sum() < 2:
            continue

        zsrc = src_depth[finite]
        psrc = profile[finite]

        # Ensure monotonic depth for interpolation.
        order = np.argsort(zsrc)
        zsrc = zsrc[order]
        psrc = psrc[order]

        ztgt = tgt_depth[:kmax + 1]
        interp_vals = np.interp(
            ztgt, zsrc, psrc, left=np.nan, right=np.nan
        )

        # Hold deepest valid value constant where MPAS is deeper than source.
        deep_mask = ztgt > zsrc[-1]
        interp_vals[deep_mask] = psrc[-1]

        # For shallower than source minimum, hold top value constant.
        shallow_mask = ztgt < zsrc[0]
        interp_vals[shallow_mask] = psrc[0]

        finite_out = np.isfinite(interp_vals)
        out[i_cell, :kmax + 1][finite_out] = interp_vals[finite_out]
        write_mask[i_cell, :kmax + 1][finite_out] = True

    return out, write_mask, limited_count


def _apply_bounds(
    field: ArrayLike,
    mask: ArrayLike,
    vmin: float,
    vmax: float,
    label: str,
    clip: bool,
) -> Tuple[ArrayLike, dict]:
    vals = field[mask]
    if vals.size == 0:
        msg = f'No valid values produced for {label}.'
        raise ValueError(msg)

    below = vals < vmin
    above = vals > vmax
    n_bad = int(np.count_nonzero(below) + np.count_nonzero(above))

    stats = {
        'min': float(np.nanmin(vals)),
        'max': float(np.nanmax(vals)),
        'count': int(vals.size),
        'n_out_of_bounds': n_bad,
    }

    if n_bad > 0 and not clip:
        msg = (
            f'{label} out-of-bounds: {n_bad} values outside [{vmin},'
            f' {vmax}]. Use --clip to clip instead of failing.'
        )
        raise ValueError(msg)

    if clip:
        field = np.array(field, copy=True)
        clip_mask = np.logical_and(
            mask, np.logical_or(field < vmin, field > vmax)
        )
        field[clip_mask] = np.clip(field[clip_mask], vmin, vmax)

    return field, stats


def _update_mpas_field(
    ds: DatasetLike,
    var_name: str,
    new_values: ArrayLike,
    write_mask: ArrayLike,
) -> None:
    if var_name not in ds:
        msg = f'MPAS variable {var_name!r} not found in restart file.'
        raise ValueError(msg)

    arr = ds[var_name].values

    if arr.ndim == 3:
        # Assume (Time, nCells, nVertLevels)
        view = np.array(arr[0, :, :], copy=True)
        view[write_mask] = new_values[write_mask]
        arr[0, :, :] = view
        ds[var_name].values[:] = arr
        return

    if arr.ndim == 2:
        # Assume (nCells, nVertLevels)
        view = np.array(arr[:, :], copy=True)
        view[write_mask] = new_values[write_mask]
        arr[:, :] = view
        ds[var_name].values[:] = arr
        return

    msg = (
        f'MPAS variable {var_name!r} must be 2D or 3D.'
        f' Found shape: {arr.shape}'
    )
    raise ValueError(msg)


def _count_deep_extrapolated_points(
    target_depth: ArrayLike,
    max_level_cell: ArrayLike,
    max_source_depth: float,
    write_mask: ArrayLike,
) -> int:
    n_cells, n_vert = write_mask.shape
    count = 0
    for i_cell in range(n_cells):
        kmax = min(int(max_level_cell[i_cell]), n_vert - 1)
        if kmax < 0:
            continue
        deep_mask = target_depth[:kmax + 1] > max_source_depth
        combined = np.logical_and(
            deep_mask, write_mask[i_cell, :kmax + 1]
        )
        count += int(np.count_nonzero(combined))
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Interpolate CFSR T/S from GRIB2 to an MPAS-Ocean'
            ' restart file.'
        )
    )

    # --- Source data: either a local file or download by year/month ---
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        '--cfsr-file',
        help='Input CFSR GRIB2 (or NetCDF) file with T/S fields.'
    )
    src_group.add_argument(
        '--year', type=int,
        help=(
            'Year for CFSR download (day-1 00Z). Use with --month.'
            ' CFSR for <=2010, CFSRv2 for >=2011.'
        )
    )

    parser.add_argument(
        '--month', type=int, default=None,
        help='Month (1-12) for CFSR download. Required with --year.'
    )
    parser.add_argument(
        '--download-dir', default='.',
        help='Directory to save downloaded CFSR file (default: cwd).'
    )
    parser.add_argument(
        '--force-download', action='store_true',
        help='Re-download even if the local file already exists.'
    )

    parser.add_argument(
        '--mpas-rst-in', required=True,
        help='Input MPAS restart file to patch.'
    )
    parser.add_argument(
        '--mpas-rst-out', required=True,
        help='Output patched MPAS restart file.'
    )

    parser.add_argument(
        '--temp-var-src', default='avg_pt',
        help='Source temperature variable name in CFSR file.'
    )
    parser.add_argument(
        '--salt-var-src', default='s',
        help='Source salinity variable name in CFSR file.'
    )
    parser.add_argument(
        '--temp-var-mpas', default='temperature',
        help='Target temperature variable name in MPAS restart.'
    )
    parser.add_argument(
        '--salt-var-mpas', default='salinity',
        help='Target salinity variable name in MPAS restart.'
    )

    parser.add_argument(
        '--depth-name', default=None,
        help='Source depth coordinate name (auto-detect if omitted).'
    )
    parser.add_argument(
        '--lat-name', default=None,
        help='Source latitude coordinate name (auto-detect if omitted).'
    )
    parser.add_argument(
        '--lon-name', default=None,
        help='Source longitude coordinate name (auto-detect if omitted).'
    )
    parser.add_argument(
        '--time-index', default=0, type=int,
        help='Time index to use from source data (if time dimension exists).'
    )

    parser.add_argument(
        '--target-depth-name', default=None,
        help=(
            'MPAS target depth variable name (defaults to refZMid or'
            ' derived from refBottomDepth).'
        )
    )
    parser.add_argument(
        '--max-level-name', default='maxLevelCell',
        help='MPAS max valid level variable name.'
    )

    parser.add_argument(
        '--temp-min', type=float, default=-2.5,
        help='Minimum allowed temperature (degC).'
    )
    parser.add_argument(
        '--temp-max', type=float, default=40.0,
        help='Maximum allowed temperature (degC).'
    )
    parser.add_argument(
        '--salt-min', type=float, default=0.0,
        help='Minimum allowed salinity (PSU).'
    )
    parser.add_argument(
        '--salt-max', type=float, default=42.0,
        help='Maximum allowed salinity (PSU).'
    )
    parser.add_argument(
        '--clip', action='store_true',
        help='Clip out-of-bounds values instead of failing.'
    )

    args = parser.parse_args()

    if args.year is not None and args.month is None:
        parser.error('--month is required when using --year.')
    if args.year is not None:
        if not (1979 <= args.year):
            msg = '--year must be >= 1979 (start of CFSR).'
            parser.error(msg)
        if not (1 <= args.month <= 12):
            msg = '--month must be between 1 and 12.'
            parser.error(msg)

    return args


def main() -> int:
    args = parse_args()

    # --- Download mode: fetch CFSR/CFSRv2 from NCEI if --year given ---
    if args.year is not None:
        url, fname = _build_cfsr_url(args.year, args.month)
        dest = os.path.join(args.download_dir, fname)
        args.cfsr_file = _download_cfsr(url, dest, force=args.force_download)

    ext = os.path.splitext(args.cfsr_file)[1].lower()
    is_grib = ext in ['.grb2', '.grb', '.grib2', '.grib']
    _import_dependencies(require_cfgrib=is_grib)

    print('Opening source CFSR dataset...')
    ds_src = _open_cfsr_dataset(args.cfsr_file)

    # Infer coordinate names if not provided.
    all_names = ds_src.coords.keys() | ds_src.variables.keys()
    depth_name = args.depth_name or _guess_name(
        ['depthBelowSea', 'depth', 'lev', 'level', 'isobaricInhPa'],
        all_names,
        'source depth coordinate',
    )
    lat_name = args.lat_name or _guess_name(
        ['latitude', 'lat', 'gridlat_0'],
        all_names,
        'source latitude coordinate',
    )
    lon_name = args.lon_name or _guess_name(
        ['longitude', 'lon', 'gridlon_0'],
        all_names,
        'source longitude coordinate',
    )

    print('Reading source temperature and salinity...')
    z_src_t, lat_src_t, lon_src_t, temp_src = _prepare_source_3d(
        ds_src,
        args.temp_var_src,
        depth_name,
        lat_name,
        lon_name,
        args.time_index,
        'temperature',
    )

    z_src_s, lat_src_s, lon_src_s, salt_src = _prepare_source_3d(
        ds_src,
        args.salt_var_src,
        depth_name,
        lat_name,
        lon_name,
        args.time_index,
        'salinity',
    )

    if not np.allclose(z_src_t, z_src_s):
        msg = (
            'Temperature and salinity source depths do not match.'
        )
        raise ValueError(msg)

    print('Opening MPAS restart dataset...')
    ds_mpas = xr.open_dataset(args.mpas_rst_in)

    if 'lonCell' not in ds_mpas or 'latCell' not in ds_mpas:
        msg = 'MPAS restart must contain lonCell and latCell.'
        raise ValueError(msg)

    lon_cell = np.rad2deg(ds_mpas['lonCell'].values.astype(float))
    lat_cell = np.rad2deg(ds_mpas['latCell'].values.astype(float))

    z_tgt = _compute_target_depths(ds_mpas, args.target_depth_name)
    max_level_cell = _read_max_level_cell(ds_mpas, args.max_level_name)

    print('Horizontal interpolation to MPAS cells...')
    temp_h = _horizontal_interpolate_levels(
        z_src_t, lat_src_t, lon_src_t, temp_src, lat_cell, lon_cell
    )
    salt_h = _horizontal_interpolate_levels(
        z_src_s, lat_src_s, lon_src_s, salt_src, lat_cell, lon_cell
    )

    print('Vertical interpolation and deep extrapolation...')
    temp_new, temp_mask, temp_limited = _vertical_interpolate_and_extrapolate(
        z_src_t, temp_h, z_tgt, max_level_cell, args.temp_min, args.temp_max
    )
    salt_new, salt_mask, salt_limited = _vertical_interpolate_and_extrapolate(
        z_src_s, salt_h, z_tgt, max_level_cell, args.salt_min, args.salt_max
    )

    temp_new, temp_stats = _apply_bounds(
        temp_new, temp_mask, args.temp_min, args.temp_max, 'Temperature',
        args.clip
    )
    salt_new, salt_stats = _apply_bounds(
        salt_new, salt_mask, args.salt_min, args.salt_max, 'Salinity',
        args.clip
    )

    print('Patching MPAS restart fields...')
    ds_out = ds_mpas.copy(deep=True)
    _update_mpas_field(ds_out, args.temp_var_mpas, temp_new, temp_mask)
    _update_mpas_field(ds_out, args.salt_var_mpas, salt_new, salt_mask)

    # --- Zero out normalVelocity everywhere ---
    if 'normalVelocity' in ds_out:
        print('Setting normalVelocity to zero everywhere...')
        ds_out['normalVelocity'].values[:] = 0.0
    else:
        print('WARNING: normalVelocity not found in MPAS restart; skipping.')

    temp_deep_count = _count_deep_extrapolated_points(
        z_tgt, max_level_cell, float(z_src_t[-1]), temp_mask
    )
    salt_deep_count = _count_deep_extrapolated_points(
        z_tgt, max_level_cell, float(z_src_s[-1]), salt_mask
    )

    print('Writing output restart...')
    ds_out.to_netcdf(args.mpas_rst_out)

    print('Done.')
    print('Diagnostics:')
    temp_msg = (
        f"  Temperature: min={temp_stats['min']:.6g}, "
        f"max={temp_stats['max']:.6g}, count={temp_stats['count']}, "
        f"oob={temp_stats['n_out_of_bounds']}, "
        f"deep_extrapolated={temp_deep_count}, "
        f"deep_limited={temp_limited}"
    )
    print(temp_msg)
    salt_msg = (
        f"  Salinity:    min={salt_stats['min']:.6g}, "
        f"max={salt_stats['max']:.6g}, count={salt_stats['count']}, "
        f"oob={salt_stats['n_out_of_bounds']}, "
        f"deep_extrapolated={salt_deep_count}, "
        f"deep_limited={salt_limited}"
    )
    print(salt_msg)

    return 0


if __name__ == '__main__':
    sys.exit(main())
