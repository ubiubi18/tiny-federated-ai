# A [280-byte rule](train.py) for integer-only federated learning

A MacBook Pro (M1 Max) trained three models. A Raspberry Pi 4 trained two.
Each sent **one 2,420-byte sum**. Both reproduced all 1,210 merged weights and all 1,797 predictions exactly.

**80% fewer weight bytes** · [24,200 for five models](https://github.com/ubiubi18/tiny-federated-ai/blob/36ed150d339c7ed286324af8d380363b98d80d0e/README.md#the-comparison) → 4,840 for two sums, excluding setup and transport.

```sh
python3 -m pip install numpy
python3 demo.py
```

[The demo](demo.py) checks both sums, the merged weights and every prediction against hashes from the native Mac–Pi run.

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

Correct predictions on 1,797 [UCI Optical Digits](https://doi.org/10.24432/C50P49) · **94.10% merged**

| Best solo | Vote | Merged | Pooled |
| ---: | ---: | ---: | ---: |
| 1,683 | 1,688 | **1,691** | 1,692 |

<details>
<summary>Try it on two computers</summary>

With NumPy installed, run `python3 demo.py mac` on one and `python3 demo.py pi` on the other.
Exchange `mac.sum` and `pi.sum`. Keep both files on each computer and run `python3 demo.py merge`.

Each model starts from 823 shared examples and learns from 600 different ones.
Each computer sums its models’ weights and sends the sum as 16-bit integers.
Both add the sums, divide by five and round once. Public data, no privacy guarantee.

</details>

[Original video](https://github.com/ubiubi18/tiny-federated-ai/releases/download/demo/mac-pi.mp4) · Alpaydin & Kaynak (1998) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
