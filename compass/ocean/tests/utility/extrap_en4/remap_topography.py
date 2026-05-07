import os
import time

import xarray as xr
from pyremap import LatLonGridDescriptor, Remapper

from compass.step import Step


class RemapTopography(Step):
    """
    A step for remapping bathymetry and ice-shelf topography to the EN4
    tracer grid
    """

    def __init__(self, test_case):
        """
        Create a new step

        Parameters
        ----------
        test_case : compass.ocean.tests.utility.extrap_en4.ExtrapEn4
            The test case this step belongs to
        """
        super().__init__(test_case, name='remap_topography', ntasks=None,
                         min_tasks=None)
        self.add_input_file(filename='temperature.nc',
                            target='../create/temperature.nc')
        self.add_output_file(filename='topography_remapped.nc')

    def setup(self):
        """
        Set up the step in the work directory, including downloading any
        dependencies.
        """
        super().setup()
        config = self.config
        topo_filename = config.get('extrap_en4', 'topo_filename')

        self.add_input_file(
            filename='topography.nc',
            target=topo_filename,
            database='bathymetry_database')

        self.ntasks = config.getint('extrap_en4', 'remap_ntasks')
        self.min_tasks = config.getint('extrap_en4', 'remap_min_tasks')

    def constrain_resources(self, available_resources):
        """
        Constrain ``cpus_per_task`` and ``ntasks`` based on the number of
        cores available to this step

        Parameters
        ----------
        available_resources : dict
            The total number of cores available to the step
        """
        config = self.config
        self.ntasks = config.getint('extrap_en4', 'remap_ntasks')
        self.min_tasks = config.getint('extrap_en4', 'remap_min_tasks')
        super().constrain_resources(available_resources)

    def run(self):
        """
        Run this step of the test case
        """
        config = self.config
        logger = self.logger
        parallel_executable = config.get('parallel', 'parallel_executable')

        method = config.get('extrap_en4', 'remap_method')

        in_descriptor = LatLonGridDescriptor.read(
            filename='topography.nc',
            lon_var_name='lon',
            lat_var_name='lat')

        # SCRIP output can exceed NetCDF3 metadata limits, so use netCDF4.
        in_descriptor.engine = 'netcdf4'
        in_descriptor.format = 'NETCDF4'

        in_mesh_name = in_descriptor.mesh_name

        out_descriptor = LatLonGridDescriptor.read(
            filename='temperature.nc',
            lon_var_name='t_lon',
            lat_var_name='t_lat')

        # Keep source and destination SCRIP output settings consistent.
        out_descriptor.engine = 'netcdf4'
        out_descriptor.format = 'NETCDF4'

        out_mesh_name = out_descriptor.mesh_name

        mapping_file_name = \
            f'map_{in_mesh_name}_to_{out_mesh_name}_{method}.nc'

        remapper = Remapper(
            ntasks=self.ntasks,
            map_filename=mapping_file_name,
            method=method,
            src_descriptor=in_descriptor,
            dst_descriptor=out_descriptor,
            parallel_exec=parallel_executable,
        )

        logger.info(
            'Starting topography remap with method=%s, ntasks=%s, map file=%s',
            method,
            self.ntasks,
            mapping_file_name,
        )

        # Avoid HDF5 file-locking failures on some shared filesystems.
        os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

        # Write SCRIP files to cwd instead of /tmp so multi-node MPI
        # jobs can access them on the shared filesystem.
        remapper.use_tmp = False

        try:
            logger.info(
                'Building remap weights with pyremap (this can take a long '
                'time for conservative remapping).'
            )
            build_start = time.perf_counter()
            remapper.build_map(logger=logger)
            logger.info(
                'Finished building remap weights in %.1f seconds.',
                time.perf_counter() - build_start,
            )

            logger.info('Applying weights with ncremap.')
            remap_start = time.perf_counter()
            remapper.ncremap(
                in_filename='topography.nc',
                out_filename='topography_remapped.nc',
                logger=logger
            )
            logger.info(
                'Finished ncremap in %.1f seconds.',
                time.perf_counter() - remap_start,
            )
        except (RuntimeError, OverflowError) as err:
            message = str(err)
            if 'HDF error' in message or 'out of bounds for int32' in message:
                logger.warning(
                    'pyremap failed while writing SCRIP/map files (%s); '
                    'falling back to xarray nearest-neighbor remap.',
                    message,
                )
                self._remap_topography_fallback()
            else:
                raise

    @staticmethod
    def _remap_topography_fallback():
        """
        Fall back to a direct nearest-neighbor remap when pyremap cannot
        write very large SCRIP files on the current filesystem/backend.
        """
        with xr.open_dataset('topography.nc') as ds_topo, \
                xr.open_dataset('temperature.nc') as ds_temp:
            ds_src = ds_topo

            target_lon = ds_temp['t_lon']
            target_lat = ds_temp['t_lat']
            source_lon_min = float(ds_src['lon'].min().values)
            target_lon_min = float(target_lon.min().values)

            if source_lon_min < 0.0 and target_lon_min >= 0.0:
                ds_src = ds_src.assign_coords(lon=(ds_src.lon % 360.0))
                ds_src = ds_src.sortby('lon')
            elif source_lon_min >= 0.0 and target_lon_min < 0.0:
                ds_src = ds_src.assign_coords(
                    lon=(((ds_src.lon + 180.0) % 360.0) - 180.0)
                )
                ds_src = ds_src.sortby('lon')

            vars_to_remap = [
                var_name for var_name in ['bathymetry', 'ocean_mask']
                if var_name in ds_src
            ]
            ds_out = ds_src[vars_to_remap].interp(
                lat=target_lat,
                lon=target_lon,
                method='nearest',
            )
            ds_out.to_netcdf('topography_remapped.nc')
