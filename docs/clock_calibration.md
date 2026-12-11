# Interval velocity calibration

This release follows the original CSPano 1.0 implementation, which selects an interval velocity multiplier from a finite candidate set. The default is:

```python
cp.GuideConfig(clock_grid=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0))
```

For each adjacent pair of observation times, the code integrates the local velocity guide once for every candidate multiplier. It compares the resulting endpoint positions with the observed target positions using the weighted energy distance and retains the candidate with the lowest score. Cell-type or terminal-fate annotations are not used for this selection.

This calculation occurs before source–target candidate paths are constructed and the population allocations are fitted. The stored interval audit is available as:

```python
calibration = model.intervals[0].audit["expression_clock_calibration"]
print(calibration["clock_grid"])
print(calibration["expression_energy_scores"])
print(calibration["selected_clock"])
```

The record also contains `selected_index` and the distance-calculation settings. Selection is relative to the supplied candidates. Selecting the smallest or largest candidate does not establish a continuous optimum or identify a uniquely determined biological speed.

To change the candidate set, supply a `GuideConfig` to a new fit:

```python
import cspano as cp

guide = cp.GuideConfig(clock_grid=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0))
model = cp.fit("cells.h5ad", time_key="day", input_mode="embedding", guide_config=guide)
```

Changing this setting changes the forecasts and can change the candidate paths and fitted outputs. `cp.refit` retains saved paths and does not recalibrate velocities. The implementation and defaults are in [_guide.py](../src/cspano/_core/_guide.py).
