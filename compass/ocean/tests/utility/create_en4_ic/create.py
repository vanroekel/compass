import os
import subprocess
from urllib.parse import urlparse

import xarray as xr
from mpas_tools.io import write_netcdf

import compass
from compass.step import Step


class Create(Step):
    """
    A step for creating EN4-based temperature and salinity files with the
    dimensions and variable names expected by the global_ocean EN4_1900 init
    namelist options.
    """

    _TEMP_CANDIDATES = ['temperature', 'TEMP', 'temp', 'thetao']
    _SALT_CANDIDATES = ['salinity', 'SALT', 'salt', 'so']
    _LAT_CANDIDATES = ['lat', 'latitude', 't_lat']
    _LON_CANDIDATES = ['lon', 'longitude', 't_lon']
    _DEPTH_CANDIDATES = ['depth', 'depth_t', 'lev', 'level']
    _TIME_CANDIDATES = ['time', 'month', 'Time']

    def __init__(self, test_case):
        """
        Create the step

        Parameters
        ----------
        test_case : compass.ocean.tests.utility.create_en4_ic.CreateEn4Ic
            The test case this step belongs to
        """
        super().__init__(test_case=test_case, name='create', ntasks=1,
                         min_tasks=1)

        self.add_output_file(filename='temperature.nc')
        self.add_output_file(filename='salinity.nc')

    def setup(self):
        """
        Set up the step in the work directory, including local or remote EN4
        input.
        """
        super().setup()

        section = self.config['create_en4_ic']
        source = section.get('source').strip().lower()

        if source == 'local':
            local_filename = self._resolve_local_path(
                section.get('local_filename').strip())
            self.add_input_file(
                filename='en4_january.nc',
                target=local_filename)
        elif source == 'download':
            url = section.get('url').strip()
            if not url:
                raise ValueError('create_en4_ic:url must be set when '
                                 'source = download')
            target = os.path.basename(urlparse(url).path)
            if not target:
                target = 'EN4_january.nc'
            self.add_input_file(filename='en4_january.nc', target=target,
                                database='initial_condition_database',
                                url=url)
        elif source == 'climatology':
            # Files are downloaded at run time; nothing to register here
            pass
        else:
            raise ValueError("create_en4_ic:source must be 'local', "
                             "'download', or 'climatology'")

    def run(self):
        """
        Create EN4 temperature and salinity files in the format expected by
        global_ocean EN4_1900 initialization.
        """
        section = self.config['create_en4_ic']
        source = section.get('source').strip().lower()

        if source == 'climatology':
            ds = self._download_and_average_climatology()
        else:
            ds = xr.open_dataset('en4_january.nc', decode_times=False)

        temp_var = self._find_name(ds, self._TEMP_CANDIDATES, 'temperature')
        salt_var = self._find_name(ds, self._SALT_CANDIDATES, 'salinity')

        temp = self._prepare_field(ds[temp_var])
        salt = self._prepare_field(ds[salt_var])

        depth_dim, lat_dim, lon_dim = temp.dims

        temp_ds = xr.Dataset()
        salt_ds = xr.Dataset()

        temp_ds['depth_t'] = ds[temp.coords[depth_dim].name].rename(
            {depth_dim: 'depth_t'})
        temp_ds['t_lat'] = ds[temp.coords[lat_dim].name].rename(
            {lat_dim: 't_lat'})
        temp_ds['t_lon'] = ds[temp.coords[lon_dim].name].rename(
            {lon_dim: 't_lon'})

        salt_ds['depth_t'] = temp_ds['depth_t']
        salt_ds['t_lat'] = temp_ds['t_lat']
        salt_ds['t_lon'] = temp_ds['t_lon']

        temp_ds['TEMP'] = temp.rename(
            {depth_dim: 'depth_t', lat_dim: 't_lat', lon_dim: 't_lon'})
        salt_ds['SALT'] = salt.rename(
            {depth_dim: 'depth_t', lat_dim: 't_lat', lon_dim: 't_lon'})

        temp_ds.attrs['source'] = 'EN4.2.2 January analysis'
        salt_ds.attrs['source'] = 'EN4.2.2 January analysis'

        write_netcdf(temp_ds, 'temperature.nc')
        write_netcdf(salt_ds, 'salinity.nc')

    def _download_and_average_climatology(self):
        """
        Download EN4 January analysis files for a range of years and return
        their average as an xarray Dataset.
        """
        section = self.config['create_en4_ic']
        start_year = int(section.get('climo_start_year'))
        end_year = int(section.get('climo_end_year'))
        base_url = section.get('climo_base_url').strip()

        logger = self.logger
        logger.info(f'Building EN4 January climatology '
                    f'{start_year}-{end_year}')

        files = []
        for year in range(start_year, end_year + 1):
            fname = f'EN.4.2.2.f.analysis.g10.{year}01.nc'
            if not os.path.exists(fname):
                url = f'{base_url}/{fname}'
                logger.info(f'Downloading {url}')
                subprocess.check_call(['wget', '-q', '-c', url])
            else:
                logger.info(f'Already have {fname}')
            files.append(fname)

        datasets = [xr.open_dataset(f, decode_times=False) for f in files]
        combined = xr.concat(datasets, dim='year')
        climo = combined.mean(dim='year', keep_attrs=True)

        # Restore coordinate variables from the first file
        for name in datasets[0].coords:
            if name not in climo.coords:
                climo.coords[name] = datasets[0].coords[name]

        climo.attrs['source'] = (
            f'EN4.2.2 January climatology {start_year}-{end_year} '
            f'(g10 bias corrections)')

        for ds in datasets:
            ds.close()

        return climo

    def _prepare_field(self, field):
        field = field.squeeze(drop=True)

        # Keep the first entry if a time-like dimension remains.
        for dim in list(field.dims):
            if dim in self._TIME_CANDIDATES or 'time' in dim.lower():
                field = field.isel({dim: 0}, drop=True)

        if len(field.dims) != 3:
            raise ValueError(f'Expected a 3D field after removing time, got '
                             f'dims {field.dims}')

        dims = list(field.dims)
        dim_map = {
            'depth': self._find_dim(dims, self._DEPTH_CANDIDATES, 'depth'),
            'lat': self._find_dim(dims, self._LAT_CANDIDATES, 'latitude'),
            'lon': self._find_dim(dims, self._LON_CANDIDATES, 'longitude')
        }

        return field.transpose(dim_map['depth'], dim_map['lat'],
                               dim_map['lon'])

    @staticmethod
    def _find_name(ds, candidates, kind):
        lower_map = {name.lower(): name for name in ds.variables}
        for candidate in candidates:
            if candidate.lower() in lower_map:
                return lower_map[candidate.lower()]

        raise ValueError(f'Could not find {kind} variable. Tried: '
                         f"{', '.join(candidates)}")

    @staticmethod
    def _find_dim(dims, candidates, kind):
        dims_lower = {dim.lower(): dim for dim in dims}
        for candidate in candidates:
            if candidate.lower() in dims_lower:
                return dims_lower[candidate.lower()]

        for dim in dims:
            dim_lower = dim.lower()
            for candidate in candidates:
                if candidate.lower() in dim_lower:
                    return dim

        raise ValueError(f'Could not infer {kind} dimension from {dims}')

    @staticmethod
    def _resolve_local_path(local_filename):
        if os.path.isabs(local_filename):
            return local_filename

        repo_root = os.path.abspath(os.path.join(
            os.path.dirname(compass.__file__), '..'))
        candidate = os.path.join(repo_root, local_filename)
        if os.path.exists(candidate):
            return candidate

        return local_filename
