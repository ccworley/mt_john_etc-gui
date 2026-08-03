# Exposure time calculator for Mt John telescopes and instruments.

This package will give estimates for the signal to noise ratio possible for given instrument setup and conditions, such as Moon phase.

## Installation

The GUI fork of the mj_etc can be installed as:
```bash
pip install git+https://github.com/ccworley/mt_john_etc-gui.git
```

The original version of the mj_etc (without gui) can be installed from:
```bash
pip install git+https://github.com/CheerfulUser/mt_john_etc.git
```

As an example: for a 22nd mag object with the 1.8m using the moaR filter on the MOA camera, a SNR of 5 should be achieved with a 400s exposure during bright time.

## Local GUI

The local Tk GUI launcher is in [get_target_etc.py](get_target_etc.py). It provides left-side controls for telescope, instrument, passband, moon phase, magnitude, required SNR, and exposure time, with live results and an embedded SNR-versus-exposure-time plot on the right.

Run it from the repository root with:

```bash
python get_target_etc.py
```

Possible telescopes and detector combinations currently are:
- B&C (0.6m; FLI imager)
- OC (0.6m, robotic; FLI imager)
- 1m (FLI imager)
- 1.8m (MOA imager)

We can set the sky brightness with the `moon_phase` variable. Options for Moon phase are:
- bright
- grey
- dark

The MOA imager currently has the following filters:
- Bessel V
- moaR
- Bessel I

The FLI imager currently has the following filters:
- Bessel BVRI
- Sloan griz
- Halpha
- O III
- Si II
- Methane

## Local test and CI commands

This repository includes a `Makefile` for running tests and the breakdown scan with one command.

Run all checks locally:

```bash
make ci
```

Run only unit tests:

```bash
make test
```

Run only the breakdown scan gate:

```bash
make scan-ci
```

You can tune the breakdown threshold used by the scan gate:

```bash
make scan-ci BREAKDOWN_MAX_FRACTION=0.30
```

The scan writes a CSV artifact by default to:

```text
development/breakdown_scan_results.csv
```

There is also a GitHub Actions workflow at `.github/workflows/ci.yml` that runs the same checks on push and pull request.

# Original Repository
Please report any issues to: ryan.ridden@canterbury.ac.nz

Once installed the etc can be called as follows. In this example we will calculate the time required to reach a SNR of 5 for a 22nd mag object with the 1.8m using the moaR filter on the MOA camera.

```python
from mj_etc import ETC
etc = ETC('moaR','MOA','1.8m',moon_phase='bright')
etc.time_for_snr(5,mag=22,plot=True)
```
![plot](./figs/test_fig.png)

So we can see that a SNR of 5 should be achieved with a 400s exposure during bright time.
