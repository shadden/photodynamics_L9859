import argparse
import numpy as np

from pathlib import Path
from astropy.table import Table
import lightkurve as lk


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare L 98-59 TESS photometry."
    )
    parser.add_argument(
        "--refresh-search",
        action="store_true",
        help="Query MAST rather than use cached search results."
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Delete cached FITS files and download fresh copies."
    )
    args = parser.parse_args()

    lcdir = Path("/Users/hadden/Papers/18_photodynamics_L9859/03_data/lightcurves")
    lcdir.mkdir(parents=True, exist_ok=True)

    search_file = lcdir / "L98_59_search.ecsv"

    # --------------------------------------------------
    # Search MAST
    # --------------------------------------------------
    if search_file.exists() and not args.refresh_search:
        print("Loading cached search results...")
        search = lk.SearchResult(Table.read(search_file))
    else:
        print("Querying MAST...")
        search = lk.search_lightcurve(
            "L 98-59",
            mission="TESS",
            author="SPOC",
            exptime=120
        )
        search.table.write(search_file, overwrite=True)

    print(search)

    if len(search) == 0:
        raise RuntimeError("No matching light curves found.")

    # --------------------------------------------------
    # Download photometry
    # --------------------------------------------------
    if args.force_download:
        print("Removing cached FITS files...")
        for f in lcdir.rglob("*_lc.fits"):
            f.unlink()

    # Lightkurve automatically reuses existing FITS files
    # and downloads any missing files.
    light_curves = search.download_all(
        download_dir=lcdir.as_posix(),
        quality_bitmask="default"
    )

    # --------------------------------------------------
    # Export photometry by sector
    # --------------------------------------------------
    outdir = lcdir / "processed"
    outdir.mkdir(exist_ok=True)

    for lc in light_curves:

        lc = lc.remove_nans()

        time = lc.time.btjd
        flux = lc.flux.value
        flux_err = lc.flux_err.value

        # Normalize by median flux
        median_flux = np.median(flux)
        flux = flux / median_flux
        flux_err = flux_err / median_flux

        outfile = outdir / f"sector_{lc.sector:03d}.npz"

        np.savez_compressed(
            outfile,
            time=time,
            flux=flux,
            flux_err=flux_err,
            quality=np.asarray(lc.quality),
            sector=lc.sector,
            exptime=120 / 86400,
            median_flux=median_flux
        )

        print(
            f"Sector {lc.sector:3d}: "
            f"{len(time):6d} cadences -> {outfile}"
        )


if __name__ == "__main__":
    main()