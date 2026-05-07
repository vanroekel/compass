#!/usr/bin/env python
"""
Download EN4 yearly zip archives, extract January analysis files, and
produce a climatological-average NetCDF file suitable for the extrap_en4
compass test.

Run this on a login node (which has internet access) *before* submitting
the extrap_en4 job to a compute node.

Usage
-----
    python download_en4.py                          # defaults: 1945-1954
    python download_en4.py --start 1950 --end 1960
    python download_en4.py -o /path/to/output.nc
"""

import argparse
import os
import subprocess
import zipfile

import xarray as xr

BASE_URL = 'https://www.metoffice.gov.uk/hadobs/en4/data/en4-2-1/EN.4.2.2'


def _extract_january(zip_path, year):
    """Extract the January file from a yearly zip.

    Delete everything else.
    """
    jan_pattern = f'EN.4.2.2.f.analysis.g10.{year}01.nc'
    with zipfile.ZipFile(zip_path, 'r') as zf:
        members = zf.namelist()
        jan_members = [m for m in members
                       if m.endswith(jan_pattern) or
                       os.path.basename(m) == jan_pattern]
        if not jan_members:
            msg = (
                f'No January file matching {jan_pattern} in {zip_path}. '
                f'Contents: {members}'
            )
            raise FileNotFoundError(msg)
        zf.extract(jan_members[0])
        extracted = jan_members[0]

    # If extracted into a subdirectory, move to cwd
    basename = os.path.basename(extracted)
    if extracted != basename:
        os.rename(extracted, basename)
        # Clean up empty parent dirs left behind
        parent = os.path.dirname(extracted)
        while parent:
            try:
                os.rmdir(parent)
            except OSError:
                break
            parent = os.path.dirname(parent)

    return basename


def download_and_average(start_year, end_year, base_url, outfile):
    """Download EN4 yearly zips, extract January, and average."""

    jan_files = []
    for year in range(start_year, end_year + 1):
        jan_nc = f'EN.4.2.2.f.analysis.g10.{year}01.nc'

        if os.path.exists(jan_nc):
            print(f'Already have {jan_nc}')
        else:
            zip_name = f'EN.4.2.2.analyses.g10.{year}.zip'
            url = f'{base_url}/{zip_name}'
            print(f'Downloading {url}')
            subprocess.check_call(['wget', '-q', '-c', url])

            print(f'Extracting January from {zip_name}')
            jan_nc = _extract_january(zip_name, year)

            # Remove the zip file to save space
            os.remove(zip_name)
            print(f'Removed {zip_name}')

        jan_files.append(jan_nc)

    print('Computing climatological average ...')
    datasets = [xr.open_dataset(f, decode_times=False) for f in jan_files]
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

    climo.to_netcdf(outfile)
    print(f'Wrote {outfile}')


def main():
    parser = argparse.ArgumentParser(
        description='Download EN4 January files and compute a climatology.')
    parser.add_argument('--start', type=int, default=1945,
                        help='First year (default: 1945)')
    parser.add_argument('--end', type=int, default=1954,
                        help='Last year (default: 1954)')
    parser.add_argument('--base-url', default=BASE_URL,
                        help='Base URL for EN4 files')
    parser.add_argument('-o', '--output', default=None,
                        help='Output filename (default: '
                             'en4_january_climo_{start}_{end}.nc)')
    args = parser.parse_args()

    if args.output is None:
        args.output = f'en4_january_climo_{args.start}_{args.end}.nc'

    download_and_average(args.start, args.end, args.base_url, args.output)


if __name__ == '__main__':
    main()
