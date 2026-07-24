# Local Cartpole Asset

This directory contains the repository-owned cartpole USD used by the local sim2real overlay.

The initial local asset is a close mirror of the upstream IsaacLab cartpole asset and is intended to be the base for future edits to:

- pole length
- pole center of mass (COM)
- pole mass
- pole inertia

The current builder also applies the measured calibration values already captured in [calib.md](/D:/cartpole/cartpole-sim2real/notes/calib.md), specifically:

- `cart_mass_kg = 0.190`
- `pole_mass_kg = 0.153`
- `pole_length_tip_m = 0.373`
- `pole_width_m = 0.017`
- `pole_com_length_m = 0.170`

## Rebuild

Run:

```powershell
python D:\cartpole\cartpole-sim2real\tools\build_local_cartpole_asset.py
```

You can also point the builder at a local or remote upstream USD:

```powershell
python D:\cartpole\cartpole-sim2real\tools\build_local_cartpole_asset.py --source-usd <path-or-url>
```

## Expected Files

- `cartpole.usd`: The local asset consumed by the task config.
- `cartpole.metadata.json`: Traceability metadata for the source used to build the local asset.
