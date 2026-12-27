# Tiny federated AI

A Mac trained three neural nets. A Raspberry Pi trained two. They averaged all five in opposite orders and got **identical weights and predictions**.

[train.py](train.py) fits the integer training and averaging rule into **280 characters**. Each copy starts from the same model trained on 823 digits, then learns from 600 different digits.

| UCI Optical Digits | Correct |
| --- | ---: |
| Five models averaged | 1,691 / 1,797 (94.10%) |
| One model trained on all the data | 1,692 / 1,797 (94.16%) |

Each model has 1,210 signed 32-bit weights when saved. **4,840 bytes per model, 24,200 bytes exchanged** before framing and setup.

```sh
python3 -m pip install numpy
python3 demo.py
```

For two computers, run `python3 demo.py mac` on one and `python3 demo.py pi` on the other. Exchange `mac.bin` and `pi.bin`. With both files in each directory, run `python3 demo.py mac.bin pi.bin` on the Mac and `python3 demo.py pi.bin mac.bin` on the Pi.

[demo.py](demo.py) downloads the same public data on each computer, prepares the starting model and checks the weights. This demo provides no data privacy.

[UCI Optical Digits](https://doi.org/10.24432/C50P49) · Alpaydin & Kaynak (1998) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
