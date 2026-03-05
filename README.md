# backgroundstress-opendis

Utilities to import FFT-based background stress fields (Module A) into OpenDiS / ExaDiS simulations.

- `background_stress.py`: provides `StressFieldSampler` and `CalForceBackgroundStress` wrappers that sample a saved `stress_field.npz` (from `niclustering2.py`) and inject the corresponding Peach–Koehler forces into an existing `CalForce` implementation.
- See sticker workflow (`sticker/sticker.py`) for how Module A generates the `.npz` file.

## Usage
```python
from extensions.background_stress import load_background_calforce
calforce = load_background_calforce(state, base_force, Path("stress_field_model180.npz"))
```
