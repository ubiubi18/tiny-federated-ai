# A [280-byte rule](train.py) for integer-only federated learning

**90.1% less model data** · [24,200 bytes for five models](https://github.com/ubiubi18/tiny-federated-ai/blob/36ed150d339c7ed286324af8d380363b98d80d0e/README.md#the-comparison) → **2,397 bytes**

A MacBook Pro M1 Max trained three models and sent **1,385 bytes**. A Raspberry Pi 4 trained two and replied with **1,012 bytes**.

Both matched all **1,210 weights** of the full merge. **Zero predictions changed** on 1,797 test digits and 1,994 unseen [Dutch digits](https://doi.org/10.24432/C5HC70).

```sh
python3 -m pip install numpy
python3 demo.py
```

[The demo](demo.py) checks both messages byte for byte. Sizes include headers and settings, excluding setup and transport.

Four models guessed **4**. One guessed **9**. Their merged model correctly read **9**.

```text
        ▒▒██▓▓
      ▓▓▒▒░░▓▓
    ▓▓▒▒░░▓▓▓▓
    ██▓▓████▒▒
  ░░████▒▒▓▓░░
        ░░▓▓
        ▒▒▒▒
        ▒▒▒▒
```

Correct predictions out of 1,797 [UCI Optical Digits](https://doi.org/10.24432/C50P49) · **94.10% merged**

| Best solo | Vote | Merged | Pooled |
| ---: | ---: | ---: | ---: |
| 1,683 | 1,688 | **1,691** | 1,692 |

<details>
<summary>Try it on two computers</summary>

1. Mac · `python3 demo.py mac` → copy `mac.bin` to the Pi.
2. Pi · `python3 demo.py pi` → copy `pi.bin` back.
3. Mac · `python3 demo.py merge`

Each model uses 823 shared and 600 distinct examples. The [lightweight codec](exchange.py) needs no pretrained table. No privacy guarantee.

</details>

[Original video](https://github.com/ubiubi18/tiny-federated-ai/releases/download/demo/mac-pi.mp4) · Alpaydin & Kaynak (1998) · Duin (1998) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
