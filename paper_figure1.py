"""
This script generates a map of the continental US with 7 random locations plotted on it.
BND* 	Bondville, Illinois 	40.05192° N 	88.37309° W 	230 m 	6 hours from UTC 	April 1994
TBL 	Table Mountain, Boulder, Colorado 	40.12498° N 	105.23680° W 	1689 m 	7 hours from UTC 	July 1995
DRA 	Desert Rock, Nevada 	36.62373° N 	116.01947° W 	1007 m 	8 hours from UTC 	March 1998
FPK 	Fort Peck, Montana 	48.30783° N 	105.10170° W 	634 m 	7 hours from UTC 	November 1994
GWN 	Goodwin Creek, Mississippi 	34.2547° N 	89.8729° W 	98 m 	6 hours from UTC 	December 1994
PSU 	Penn. State Univ., Pennsylvania 	40.72012° N 	77.93085° W 	376 m 	5 hours from UTC 	June 1998
SXF 	Sioux Falls, South Dakota 	43.73403° N 	96.62328° W 	473 m 	6 hours from UTC 	June 2003

SGP 	ARM Southern Great Plains Facility, Oklahoma 	36.60406° N 	97.48525° W 	314 m 	6 hours from UTC (not included)

Figure Caption:
Locations of the 7 SURFRAD sites used in this study. Station acronyms correspond the following sites:
Bondville, Illinois (BND), Table Mountain, Boulder, Colorado (TBL), Desert Rock, Nevada (DRA), Fort Peck, Montana (FPK), Goodwin Creek, Mississippi (GWN), Penn State University, Pennsylvania (PSU), and Sioux Falls, South Dakota (SXF). The Southern Great Plains Facility in Oklahoma (SGP) was not used in this study and is thus absent from this figure.

Cite as: NOAA Earth System Research Laboratory, 1995: Surface Radiation Budget (SURFRAD) Network Observations. [indicate subset used]. NOAA National Centers for Environmental Information. [access date].

"""

# %%

import numpy as np
import os
import pandas as pd

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from paper_figure_supp1 import load_and_mask_surfrad, load_and_mask_nwp

figure_dir = "figures"

if __name__ == "__main__":


    # Specify input and output fields and naming.
    load_path = "data/processed_timeseries"
    save_figs = False
    surfrad_sitename = "gwn"

    surfrad_var = "ghi"
    surfrad_clearsky_var = f"clearsky_{surfrad_var}"
    nwp_var = "dswrf"
    utc_shift = -6

    save_dir = os.path.join(
        "figures",
        "paper_figures",
    )

    if save_figs and (not os.path.exists(save_dir)):
        os.makedirs(save_dir)

    nwp_datavars = [
        "dswrf",
        "vbdsf",
        "vddsf",
    ]

    year_start = 2024
    month_start = 3
    day_start = 1

    year_end = 2024
    month_end = 7
    day_end = 8

    data_datetime_start = pd.Timestamp(year_start, month_start, day_start)
    data_datetime_end = pd.Timestamp(year_end, month_end, day_end)

    datestring = data_datetime_start.strftime("%Y%m%d_") + data_datetime_end.strftime(
        "%Y%m%d"
    )

    surfrad_ds, surfrad_masks = load_and_mask_surfrad(
        load_path,
        surfrad_sitename,
        data_datetime_start,
        data_datetime_end,
    )
    surfrad_ds = surfrad_ds.load()
    nwp_ds, nwp_masks = load_and_mask_nwp(
        load_path,
        data_datetime_start,
        data_datetime_end,
        nwp_datavars,
    )

    # Collapse the forecast time dimension so the forecasts
    # appear as a timeseries. Must select a <= 24 hour forecast
    # window so there are no forecast overlaps.
    nwp_dayahead_ds = nwp_ds.sum(dim="time", min_count=1).load()
    # %%

    fontsize = 16
    fig = plt.figure(figsize=(10, 10))
    grid = fig.add_gridspec(2, 3, height_ratios=(2.2, 1), hspace=0.1)

    # Create the map of the continental US in the top row.
    ax = fig.add_subplot(
        grid[0, :],
        projection=ccrs.LambertConformal(
            central_longitude=-95,
            central_latitude=35,
        ),
    )

    # Set the extent to cover the continental US
    ax.set_extent([-120, -70, 24, 50], crs=ccrs.PlateCarree())

    # Add map features
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    ax.add_feature(cfeature.STATES, edgecolor='gray')
    ax.add_feature(cfeature.LAND, facecolor='lightgray')
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue')
    ax.add_feature(cfeature.COASTLINE)

    # Location coordinates for the 7 sites
    locations_dict = {
        'BND': (88.37, 40.05),  # Bondville, Illinois
        'TBL': (105.24, 40.12),  # Table Mountain, Boulder, Colorado
        'DRA': (116.02, 36.62),  # Desert Rock, Nevada
        'FPK': (105.10, 48.31),  # Fort Peck, Montana
        'GWN': (89.87, 34.25),   # Goodwin Creek, Mississippi
        'PSU': (77.93, 40.72),   # Penn State University, Pennsylvania
        'SXF': (96.62, 43.73)    # Sioux Falls, South Dakota
    }
    latlon_array = np.array(list(locations_dict.values()))

    # Plot the random locations
    ax.scatter(360 - latlon_array[:,0], latlon_array[:,1], color='red', s=80, marker='o', 
            transform=ccrs.PlateCarree(), zorder=10, label='SURFRAD Site Locations')

    # Annotate the random locations with their coordinates
    for label in locations_dict:
        _lon = locations_dict[label][0]
        _lat = locations_dict[label][1]
        ax.text(360 - _lon + 0.5, _lat + 0.5, f'{label}', 
                transform=ccrs.PlateCarree(), fontsize=14, color='red')

    # Add panel label and legend.
    ax.text(
        0.02,
        0.96,
        "a.",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fontsize,
    )
    plt.legend()

    # Plot three example days in the bottom row.
    surfrad_var = "ghi"
    nwp_var = "dswrf"
    surfrad_data = surfrad_ds[surfrad_var]
    nwp_data = nwp_dayahead_ds[nwp_var].sel(location=surfrad_sitename)

    # Shift so the time is UTC - 6 hours so days contain all sunlit timesteps.
    nwp_data["valid_time"] = nwp_data["valid_time"] - np.timedelta64(6, "h")
    surfrad_data["valid_time"] = surfrad_data["valid_time"] - np.timedelta64(6, "h")

    axs = [fig.add_subplot(grid[1, index]) for index in range(3)]
    # days = ["2024-05-01", "2024-06-19", "2024-07-04"]
    days = ["2024-04-01", "2024-05-01", "2024-06-01"]
    for ax, date in zip(axs, days):

        ax.set_title(date)
        _nwp_day = nwp_data.sel(valid_time=date)
        _surfrad_day = surfrad_data.sel(valid_time=date)

        ax.plot(
            _surfrad_day.valid_time.dt.hour,
            _surfrad_day,
            label="SURFRAD",
            color="black",
            alpha=0.8,
            linestyle="solid",
            linewidth=1,
        )

        for _nwp_source in _nwp_day.nwp_source:

            _forecast_data = _nwp_day.sel(nwp_source=_nwp_source)
            if _nwp_source == "rrfs_control":
                alpha = 0.8
                linestyle = "solid"
                color = "blue"
            elif _nwp_source == "hrrr":
                alpha = 0.8
                linestyle = "solid"
                color = "red"
            else:
                alpha = 0.5
                linestyle = "dashed"
                color = "blue"
            ax.plot(
                _forecast_data.valid_time.dt.hour,
                _forecast_data,
                label=str(_nwp_source.values),
                color=color,
                alpha=alpha,
                linestyle=linestyle,
                linewidth=1,
            )

            # ax.set_ylim(-10, 1000)
            ax.set_ylim(0, 1020)
            ax.set_xlim(0, 23)
            ax.set_ylabel("GHI (Wm$^{-2}$)", fontsize=fontsize)
            ax.tick_params(axis="both", labelsize=fontsize - 4)
            handles, labels = ax.get_legend_handles_labels()
    axs[1].legend(
        handles[:4],
        ["Observations", "HRRR", "RRFS Control", "RRFS Members 1-5"],
        loc="lower right",
    )
    for ax,label in zip(axs, ["b.", "c.", "d."]):
        ax.grid(visible=True, which="both", alpha=0.5)
        ax.text(0.06, 0.9, label, transform=ax.transAxes, ha="center", fontsize=fontsize)
        ax.set_facecolor('whitesmoke')
    for ax in axs[1:]:
        ax.set_yticklabels([""])
        ax.set_ylabel("")
    fig.text(0.5, 0.06, "Hour of the Day", ha="center", fontsize=fontsize)

    # %%
    fig.savefig(
        f'{figure_dir}/paper_figures/fig1_overview.pdf',
        dpi=150,
        bbox_inches='tight'
    )
    fig.savefig(
        f'{figure_dir}/paper_figures/fig1_overview.png',
        dpi=200,
        bbox_inches='tight'
    )
# %%
