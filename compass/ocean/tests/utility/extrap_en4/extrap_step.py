import os
from datetime import datetime
from functools import partial
from multiprocessing import Pool

import numpy as np
import progressbar
import xarray as xr
from scipy.signal import convolve2d

from compass.step import Step


class ExtrapStep(Step):
    """
    Extrapolate EN4 temperature and salinity into missing ocean regions,
    then land and grounded ice.

    Attributes
    ----------
    temp_filename : str
        The name of the output temperature file after extrapolation

    salt_filename : str
        The name of the output salinity file after extrapolation
    """

    def __init__(self, test_case):
        """
        Create a new step

        Parameters
        ----------
        test_case : compass.ocean.tests.utility.extrap_en4.ExtrapEn4
            The test case this step belongs to
        """
        super().__init__(test_case=test_case, name='extrap', cpus_per_task=64,
                         min_cpus_per_task=1, openmp_threads=1)

        self.add_input_file(
            filename='temperature.nc',
            target='../create/temperature.nc')

        self.add_input_file(
            filename='salinity.nc',
            target='../create/salinity.nc')

        self.add_input_file(
            filename='topography.nc',
            target='../remap_topography/topography_remapped.nc')

        self.temp_filename = None
        self.salt_filename = None

    def setup(self):
        """
        Determine output filenames and resources
        """
        super().setup()
        now = datetime.now()
        datestring = now.strftime('%Y%m%d')
        self.temp_filename = f'temperature.extrap.{datestring}.nc'
        self.salt_filename = f'salinity.extrap.{datestring}.nc'
        self.add_output_file(self.temp_filename)
        self.add_output_file(self.salt_filename)
        self.cpus_per_task = self.config.getint('extrap_en4',
                                                'extrap_cpus_per_task')

    def run(self):
        """
        Extrapolate EN4 temperature and salinity into ice-shelf cavities,
        then into grounded ice and land.
        """
        pool = Pool(self.cpus_per_task)

        self._make_3d_ocean_mask()

        # extrapolate horizontally using the ocean mask
        self._extrap_horiz(use_ocean_mask=True, pool=pool)

        # extrapolate vertically using the ocean mask
        self._extrap_vert(use_ocean_mask=True)

        # extrapolate horizontally into land and grounded ice
        self._extrap_horiz(use_ocean_mask=False, pool=pool)

        # extrapolate vertically into land and grounded ice
        self._extrap_vert(use_ocean_mask=False)

        pool.terminate()

    @staticmethod
    def _make_3d_ocean_mask():
        topo_filename = 'topography.nc'
        temp_filename = 'temperature.nc'
        out_filename = 'ocean_mask.nc'

        with xr.open_dataset(topo_filename) as ds_topo:
            bathymetry = ds_topo.bathymetry
            ocean_mask = ds_topo.ocean_mask

            with xr.open_dataset(temp_filename) as ds_temp:
                depth = ds_temp.depth_t
                t_lat = ds_temp.t_lat
                t_lon = ds_temp.t_lon

                z_top = xr.DataArray(
                    _depth_top_from_midpoints(depth.values),
                    dims=('depth_t',),
                    coords={'depth_t': depth.values})

                ds_out = xr.Dataset()
                ds_out['depth_t'] = depth
                ds_out['t_lat'] = t_lat
                ds_out['t_lon'] = t_lon

                ocean_mask_3d = np.logical_and(
                    bathymetry <= z_top,
                    ocean_mask >= 0.5).astype(int)

                ocean_mask_3d = ocean_mask_3d.transpose('depth_t',
                                                        't_lat',
                                                        't_lon')

                ds_out['ocean_mask'] = ocean_mask_3d
                ds_out.to_netcdf(out_filename)

    def _extrap_horiz(self, use_ocean_mask, pool):
        logger = self.logger

        if use_ocean_mask:
            temp_in = 'temperature.nc'
            salt_in = 'salinity.nc'
            out_filename = 'extrap_ocean/en4_extrap_horiz.nc'
            progress_dir = 'extrap_ocean/extrap_horiz'
        else:
            temp_in = 'extrap_ocean/en4_extrap.nc'
            salt_in = 'extrap_ocean/en4_extrap.nc'
            out_filename = 'extrap_land/en4_extrap_horiz.nc'
            progress_dir = 'extrap_land/extrap_horiz'

        try:
            os.makedirs(progress_dir)
        except FileExistsError:
            pass

        with xr.open_dataset(temp_in) as ds_temp:
            ndepth = ds_temp.sizes['depth_t']
            dims = ds_temp.TEMP.dims

        logger.info('  Horizontally extrapolating EN4 data...')
        progress = self.log_filename is None

        if progress:
            widgets = ['  ', progressbar.Percentage(), ' ',
                       progressbar.Bar(), ' ', progressbar.ETA()]
            bar = progressbar.ProgressBar(widgets=widgets,
                                          maxval=ndepth).start()
        else:
            bar = None

        partial_func = partial(_extrap_level, use_ocean_mask, temp_in,
                               salt_in, progress_dir)

        depth_indices = range(ndepth)
        files = list()
        for depth_index, tmp_filename in enumerate(
                pool.imap(partial_func, depth_indices)):
            files.append(tmp_filename)
            if progress:
                bar.update(depth_index + 1)

        if progress:
            bar.finish()

        ds_out = xr.open_mfdataset(files, combine='nested',
                                   concat_dim='depth_t')
        for field_name in ['TEMP', 'SALT']:
            ds_out[field_name] = ds_out[field_name].transpose(*dims)
        ds_out.to_netcdf(out_filename)

    def _extrap_vert(self, use_ocean_mask):
        logger = self.logger

        if use_ocean_mask:
            in_filename = 'extrap_ocean/en4_extrap_horiz.nc'
            out_filename = 'extrap_ocean/en4_extrap.nc'
        else:
            in_filename = 'extrap_land/en4_extrap_horiz.nc'
            out_filename = 'extrap_land/en4_extrap.nc'

        ds = xr.open_dataset(in_filename)

        if use_ocean_mask:
            ds_mask = xr.open_dataset('ocean_mask.nc')
            ocean_mask = ds_mask.ocean_mask
        else:
            ocean_mask = None

        ndepth = ds.sizes['depth_t']

        logger.info('  Vertically extrapolating EN4 data...')
        progress = self.log_filename is None
        if progress:
            widgets = [f'  TEMP z=1/{ndepth}: ',
                       progressbar.Percentage(), ' ',
                       progressbar.Bar(), ' ', progressbar.ETA()]
            bar = progressbar.ProgressBar(widgets=widgets,
                                          maxval=2 * ndepth).start()
        else:
            bar = None

        count = 0
        for field_name in ['TEMP', 'SALT']:
            slices = [ds[field_name].isel(depth_t=0).drop_vars(['depth_t'])]
            for depth_index in range(1, ndepth):
                field = ds[field_name]
                field_above = field.isel(depth_t=depth_index - 1)
                field_local = field.isel(depth_t=depth_index)
                mask = field_local.isnull()
                if ocean_mask is not None:
                    mask = np.logical_and(mask,
                                          ocean_mask.isel(
                                              depth_t=depth_index))
                field_local = xr.where(mask, field_above, field_local)
                slices.append(field_local)

                count += 1
                if progress:
                    bar.widgets[0] = \
                        f'  {field_name} z={depth_index + 1}/{ndepth}: '
                    bar.update(count)

            field = xr.concat(slices, dim='depth_t')
            attrs = ds[field_name].attrs
            dims = ds[field_name].dims
            ds[field_name] = field.transpose(*dims)
            ds[field_name].attrs = attrs

        if progress:
            bar.finish()

        ds.to_netcdf(out_filename)

        if not use_ocean_mask:
            self._split_output(out_filename)

    def _split_output(self, filename):
        with xr.open_dataset(filename) as ds:
            temp_ds = xr.Dataset()
            salt_ds = xr.Dataset()

            for coord in ['depth_t', 't_lat', 't_lon']:
                temp_ds[coord] = ds[coord]
                salt_ds[coord] = ds[coord]

            # EN4 temperatures are in Kelvin but MPAS-O initial conditions
            # expect potential temperature in degrees Celsius.
            temp_ds['TEMP'] = ds['TEMP'] - 273.15
            salt_ds['SALT'] = ds['SALT']

            temp_ds['TEMP'].attrs = dict(ds['TEMP'].attrs)
            temp_ds['TEMP'].attrs['units'] = 'degree_Celsius'

            temp_ds.attrs['source'] = 'EN4.2.2 January analysis, extrapolated'
            salt_ds.attrs['source'] = 'EN4.2.2 January analysis, extrapolated'

            temp_ds.to_netcdf(self.temp_filename)
            salt_ds.to_netcdf(self.salt_filename)


def _extrap_level(use_ocean_mask, temp_in, salt_in, progress_dir,
                  depth_index):

    out_filename = os.path.join(progress_dir, f'en4_lev_{depth_index}.nc')
    ds_temp = xr.open_dataset(temp_in).isel(depth_t=depth_index)
    ds_salt = xr.open_dataset(salt_in).isel(depth_t=depth_index)

    ds = xr.merge([ds_temp, ds_salt], compat='override')

    if use_ocean_mask:
        ds_mask = xr.open_dataset('ocean_mask.nc').isel(depth_t=depth_index)
        ocean_mask = ds_mask.ocean_mask.values
    else:
        ocean_mask = None

    field = ds.TEMP.values

    # a small averaging kernel
    x = np.arange(-1, 2)
    x, y = np.meshgrid(x, x)
    kernel = np.exp(-0.5 * (x**2 + y**2))

    # a threshold for extrapolation weights to be considered valid
    threshold = 0.01

    valid = np.isfinite(field)
    orig_mask = valid
    if ocean_mask is not None:
        invalid_after_fill = np.logical_not(np.logical_or(valid, ocean_mask))
    else:
        invalid_after_fill = None

    fields = dict(TEMP=ds.TEMP.values.copy(),
                  SALT=ds.SALT.values.copy())

    nlon = field.shape[1]

    lon_with_halo = np.array([nlon - 2, nlon - 1] + list(range(nlon)) + [0, 1])
    lon_no_halo = list(range(2, nlon + 2))

    prev_fill_count = 0

    while True:
        valid_weight_sum = _extrap_with_halo(valid, kernel, valid,
                                             lon_with_halo, lon_no_halo)
        if invalid_after_fill is not None:
            valid_weight_sum[invalid_after_fill] = 0.

        new_valid = valid_weight_sum > threshold

        # do not overwrite original data, only fill extrapolated points
        fill_mask = np.logical_and(new_valid, np.logical_not(orig_mask))

        fill_count = np.count_nonzero(fill_mask)
        if fill_count == prev_fill_count:
            break

        for field_name, field in fields.items():
            field_extrap = _extrap_with_halo(field, kernel, valid,
                                             lon_with_halo, lon_no_halo)

            field[fill_mask] = \
                field_extrap[fill_mask] / valid_weight_sum[fill_mask]

        valid = new_valid
        prev_fill_count = fill_count

    for field_name, field in fields.items():
        if invalid_after_fill is not None:
            field[invalid_after_fill] = np.nan
        attrs = ds[field_name].attrs
        dims = ds[field_name].dims
        ds[field_name] = (dims, field)
        ds[field_name].attrs = attrs

    ds.to_netcdf(out_filename)
    return out_filename


def _extrap_with_halo(field, kernel, valid, lon_with_halo, lon_no_halo):
    field = field.copy()
    field[np.logical_not(valid)] = 0.
    field_with_halo = field[:, lon_with_halo]
    field_extrap = convolve2d(field_with_halo, kernel, mode='same')
    field_extrap = field_extrap[:, lon_no_halo]
    return field_extrap


def _depth_top_from_midpoints(depth):
    """
    Compute top interface depths (negative down) from positive depth midpoints.
    """
    depth = np.asarray(depth)
    if depth.size == 0:
        raise ValueError('depth_t must contain at least one level')

    z_top = np.zeros(depth.size)
    if depth.size > 1:
        z_top[1:] = 0.5 * (depth[:-1] + depth[1:])
    return -z_top
