import ilamb3
import ilamb3.dataset as dset
import numpy as np
import pandas as pd
import xarray as xr
from intake_esgf import ESGFCatalog


def fetch_model_data(
    models: list[str], variable_id: str, year_start: int = 2000, year_end: int = 2020
) -> dict[str, xr.Dataset]:
    cat = (
        ESGFCatalog()
        .search(
            experiment_id="historical",
            source_id=models,
            file_start=f"{year_start}-01",
            file_end=f"{year_end}-01",
            variable_id=variable_id,
            frequency="mon",
        )
        .remove_ensembles()
    )
    dsd = cat.to_dataset_dict(
        ignore_facets=["institution_id", "member_id", "grid_label"], add_measures=False
    )
    return dsd


def fetch_ilamb_data(keys: list[str]) -> dict[str, xr.Dataset]:
    reg = ilamb3.ilamb_catalog()
    dsd = {key.split("/")[1]: xr.load_dataset(reg.fetch(key)) for key in keys}
    return dsd


def _apply_land_mask(ds: xr.Dataset) -> xr.Dataset:
    land = (
        xr.open_dataset(ilamb3.ilamb_catalog().fetch("regions/GlobalLandNoAnt.nc"))[
            "ids"
        ]
        .interp(lat=ds["lat"], lon=ds["lon"])
        .notnull()
    )
    # make all non-land areas NaN
    ds = xr.where(land, xr.where(ds.notnull(), ds, 0.0), np.nan, keep_attrs=True)
    return ds


def to_data_cube(
    dsd: dict[str, xr.Dataset], variable_id: str, unit: str, res: float = 0.5
) -> xr.Dataset:
    lat = np.linspace(-90 + 0.5 * res, 90 - 0.5 * res, int(round(180 / res)))
    lon = np.linspace(-180 + 0.5 * res, 180 - 0.5 * res, int(round(360 / res)))
    dad = {
        key: dset.convert(
            dset.integrate_time(dset.shift_lon(ds), variable_id, mean=True),
            unit,
            variable_id,
        )
        .interp(lat=lat, lon=lon)
        .reset_coords(drop=True)
        for key, ds in dsd.items()
    }
    index = pd.Index([key for key in dad], name="source")
    da = xr.concat([da for _, da in dad.items()], index).drop_attrs()  # type: ignore
    da.load()
    da.attrs = {"long_name": variable_id, "units": unit}
    ds = da.to_dataset()
    ds = _apply_land_mask(ds)
    return ds


if __name__ == "__main__":
    # script inputs
    MODEL_VARIABLE = "cVeg"
    OBS_VARIABLE = "biomass"
    UNITS = "Mg ha-1"
    RES = 0.5

    dsd = fetch_model_data(
        [
            "ACCESS-ESM1-5",
            "CanESM5",
            "CESM2",
            "CMCC-ESM2",
            "EC-Earth3-Veg",
            "GFDL-ESM4",
            "IPSL-CM6A-LR",
            "MIROC-ES2L",
            "MPI-ESM1-2-LR",
            "MRI-ESM2-0",
            "NorESM2-LM",
            "SAM0-UNICON",
            "TaiESM1",
            "UKESM1-0-LL",
        ],
        MODEL_VARIABLE,
    )
    ds = to_data_cube(dsd, MODEL_VARIABLE, UNITS, RES)
    ds.to_netcdf(f"CMIP6_{MODEL_VARIABLE}_{RES}.nc")

    dsd = fetch_ilamb_data(
        [
            "biomass/XuSaatchi2021/XuSaatchi.nc",
            "biomass/ESACCI/biomass.nc",
            "biomass/GEOCARBON/biomass.nc",
        ],
    )
    ds = to_data_cube(dsd, OBS_VARIABLE, UNITS, RES)
    ds.to_netcdf(f"obs_{OBS_VARIABLE}_{RES}.nc")
