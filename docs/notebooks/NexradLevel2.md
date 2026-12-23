---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.1
  main_language: python
kernelspec:
  display_name: Python 3
  name: python3
---

# NEXRAD Level 2

```{code-cell}
import cmweather  # noqa
import xarray as xr
from open_radar_data import DATASETS

import xradar as xd
```

## Download

Fetching NEXRAD Level2 radar data file from [open-radar-data](https://github.com/openradar/open-radar-data) repository.

```{code-cell}
filename = DATASETS.fetch("KATX20130717_195021_V06")
```

## xr.open_dataset

Making use of the xarray `nexradlevel2` backend. We also need to provide the group. Note, that we are using CfRadial2 group access pattern.

```{code-cell}
ds = xr.open_dataset(filename, group="sweep_0", engine="nexradlevel2")
display(ds)
```

```{code-cell}
ds
```

```{code-cell}
import numpy as np

np.testing.assert_almost_equal(ds.sweep_fixed_angle.values, 0.4833984)
```

### Plot Time vs. Azimuth

```{code-cell}
ds.azimuth.plot()
```

### Plot Range vs. Time

We need to sort by time and specify the y-coordinate.

```{code-cell}
ds.DBZH.sortby("time").plot(y="time", cmap="HomeyerRainbow")
```

### Plot Range vs. Azimuth

```{code-cell}
ds.DBZH.plot(cmap="HomeyerRainbow")
```

## backend_kwargs

Beside `ray_dim` there are several additional backend_kwargs for the nexradlevel2 backend, which handle different aspects of angle alignment. This comes into play, when azimuth and/or elevation arrays are not evenly spacend and other issues.

```{code-cell}
help(xd.io.NexradLevel2BackendEntrypoint)
```

```{code-cell}
ds = xr.open_dataset(filename, group="sweep_0", engine="nexradlevel2", ray_dim="time")
display(ds)
```

## open_nexradlevel2_datatree

The same works analoguous with the datatree loader. But additionally we can provide a sweep string, number or list.

```{code-cell}
help(xd.open_datatree)
```

```{code-cell}
dtree = xd.open_datatree(filename, engine="nexradlevel2", sweep=4)
display(dtree)
```

### Plot Sweep Range vs. Time

```{code-cell}
dtree["sweep_4"].dataset.DBZH.sortby("time").plot(y="time", cmap="HomeyerRainbow")
```

### Plot Sweep Range vs. Azimuth

```{code-cell}
dtree["sweep_4"].dataset.DBZH.plot(cmap="HomeyerRainbow")
```

```{code-cell}
dtree = xd.open_datatree(filename, engine="nexradlevel2", sweep="sweep_8")
display(dtree)
```

```{code-cell}
dtree = xd.open_datatree(filename, engine="nexradlevel2", sweep=[0, 1, 8])
display(dtree)
```

```{code-cell}
dtree["sweep_0"]["sweep_fixed_angle"].values
```

```{code-cell}
dtree["sweep_8"]["sweep_fixed_angle"].values
```

```{code-cell}
dtree = xd.open_datatree(filename, engine="nexradlevel2")
display(dtree)
```

```{code-cell}
dtree["sweep_1"]
```

## Optional groups: radar_calibration

With `optional_groups=True` the datatree also has the metadata groups. The NEXRAD Level II reader fills `radar_calibration` from the volume (`VOL`) and radial (`RAD`) data blocks of the first radial: transmit power in dBm, noise level and the system differential phase.

```{code-cell}
dtree = xd.open_datatree(filename, engine="nexradlevel2", sweep=0, optional_groups=True)
display(dtree["radar_calibration"].dataset)
```

```{code-cell}
import numpy as np

np.testing.assert_almost_equal(dtree["radar_calibration"].xmit_power_h, 82.48, 2)
np.testing.assert_almost_equal(dtree["radar_calibration"].noise_hc, -78.61, 2)
```

The noise level and the transmit power are those of the first radial of a cut, and both change between cuts. If the selected cuts disagree about a value, it is left out of the group and a warning lists it, so that the group does not hold a value which is only right for some of the cuts. Which values these are depends on the file: for this file only the noise level (more recent files also have a transmit power which differs between the cuts, and then only `system_phidp` is left). Select the cut whose values you need with `sweep=`:

```{code-cell}
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    dtree = xd.open_datatree(filename, engine="nexradlevel2", optional_groups=True)
print([str(w.message) for w in caught if "differ" in str(w.message)])
assert "noise_hc" not in dtree["radar_calibration"]
assert "system_phidp" in dtree["radar_calibration"]

dtree = xd.open_datatree(filename, engine="nexradlevel2", sweep=2, optional_groups=True)
print("sweep 2: noise_hc =", float(dtree["radar_calibration"].noise_hc))
```

## Reserved gate codes

The lowest codes of each moment are reserved (ICD 2620002AA, Table XVII-I). They are `NaN` by default. With `mask_and_scale=False` the codes are kept, and code 0 is the `_FillValue`. See the [importers](../importers.md) page for the details.

### Range folded gates

Code 0 is below threshold and code 1 is range folded: there is an echo, but its range is ambiguous (note 21). `flag_values` and `flag_meanings` name code 1.

```{code-cell}
filename = DATASETS.fetch("KILX20230629_154426_V06")

with xr.open_dataset(
    filename, group="sweep_1", engine="nexradlevel2", mask_and_scale=False
) as ds:
    raw = ds[["VRADH"]].load().xradar.georeference()
for name in ("x", "y"):
    raw[name] = raw[name] / 1000
    raw[name].attrs["units"] = "km"

print("flag_values:", raw.VRADH.flag_values)
print("flag_meanings:", raw.VRADH.flag_meanings)
```

```{code-cell}
range_folded = raw.VRADH == 1
print("range folded gates:", int(range_folded.sum()))
```

xarray does not mask `flag_values`. Mask the reserved codes before decoding; this gives the velocity of the default open. The flags describe the raw codes only, so remove them from the decoded data.

```{code-cell}
vradh = xr.decode_cf(raw[["VRADH"]].where(raw.VRADH > 1)).VRADH
del vradh.attrs["flag_values"], vradh.attrs["flag_meanings"]
```

The default velocity is blank at the range folded gates. The raw codes show where they are (purple).

```{code-cell}
import matplotlib as mpl
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
for ax in axes:
    im = vradh.plot(
        x="x", y="y", ax=ax, cmap="RdBu_r", vmin=-30, vmax=30, add_colorbar=False
    )
    ax.set(xticks=[-200, 0, 200], yticks=[-200, 0, 200], aspect="equal")
range_folded.where(range_folded).plot(
    x="x",
    y="y",
    ax=axes[1],
    cmap=mpl.colors.ListedColormap(["purple"]),
    add_colorbar=False,
)
axes[0].set_title("Default")
axes[1].set_title("Range folded gates in purple")
fig.colorbar(im, ax=axes, label="VRADH [m/s]")
plt.show()
```

### Clutter filter flags

The low codes of `CCORH` (clutter filter power removed) say what the clutter filter did at a gate (note 30). `flag_values` and `flag_meanings` name codes 1 and 2.

```{code-cell}
with xr.open_dataset(
    DATASETS.fetch("KILX20230629_154426_V06"),
    group="sweep_0",
    engine="nexradlevel2",
    mask_and_scale=False,
) as ds:
    raw = ds[["CCORH"]].load().xradar.georeference()
for coord in ("x", "y"):
    raw[coord] = raw[coord] / 1000
    raw[coord].attrs["units"] = "km"

flag_values = raw.CCORH.flag_values
flag_meanings = raw.CCORH.flag_meanings.split()
for value, meaning in zip(flag_values, flag_meanings):
    print(value, meaning, int((raw.CCORH == value).sum()), "gates")
print("code 0:", int((raw.CCORH == 0).sum()), "gates")
```

Code 0 means that the clutter filter was not applied. It is also the `_FillValue` and stands for gates without data, so it is not listed as a flag. The map shows it in grey, and the two flags with their names from `flag_meanings`.

```{code-cell}
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

colors = ["lightgrey", "darkorange", "navy"]
labels = ["clutter filter not applied, or no data", *flag_meanings]

fig, ax = plt.subplots(figsize=(6, 6.5), layout="constrained")
raw.CCORH.where(raw.CCORH.isin([0, *flag_values])).plot(
    x="x", y="y", ax=ax, cmap=ListedColormap(colors), vmin=0, vmax=2, add_colorbar=False
)
ax.set(xlim=(-150, 150), ylim=(-150, 150), aspect="equal")
ax.set_title("CCORH clutter filter flags")
fig.legend(
    handles=[Patch(color=c, label=m) for c, m in zip(colors, labels)],
    loc="outside lower center",
)
plt.show()
```

The blank gates have higher codes, they hold the removed power.
