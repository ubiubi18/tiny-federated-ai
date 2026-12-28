# Integer-only federated learning in 280 characters

Can a Mac and a Raspberry Pi teach each other to read handwritten digits?

The Mac trained three models. The Pi trained two. They exchanged *weights*, the numbers each model learned. Both computers averaged the five sets and got **the same model, down to the last byte**.

The merged model read **1,691 of 1,797 digits correctly**, eight more than the best model on its own.

[![Five models merge into one. Accuracy rises from 93.66% for the best individual model to 94.10% for the merged model.](https://github.com/ubiubi18/tiny-federated-ai/releases/download/demo/merge.gif)](https://github.com/ubiubi18/tiny-federated-ai/releases/download/demo/mac-pi.mp4)


## The comparison

All five copies started from one model trained on 823 images. Each learned from 600 different images. For comparison, one copy learned from all 3,000 new images together.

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

Correct predictions on 1,797 [UCI Optical Digits](https://doi.org/10.24432/C50P49)

| Best solo | Vote | Merged | Pooled |
| ---: | ---: | ---: | ---: |
| 1,683 | 1,688 | **1,691** | 1,692 |

The merged model beat all five individual models. Pooling the data got one more answer right. The computers exchanged **4,840 bytes per model**, or **24,200 bytes** before transfer overhead.

[train.py](train.py) trains and averages the models in **280 characters** of integer-only NumPy code. [demo.py](demo.py) handles setup, files and scoring.

## Try it

Run the full comparison on one computer with Python 3.

```sh
python3 -m pip install numpy
python3 demo.py
```

For two computers, install NumPy on both. Run these steps from the repository folder.

| Step | Mac | Raspberry Pi |
| --- | --- | --- |
| Train | `python3 demo.py mac` | `python3 demo.py pi` |
| Exchange files | Copy `mac.bin` to the Pi | Copy `pi.bin` to the Mac |
| Merge | `python3 demo.py mac.bin pi.bin` | `python3 demo.py pi.bin mac.bin` |

Keep both files on each computer. They average in opposite orders, check the weights and print `merged 1691 / 1797`.

Each computer downloads the public dataset. This demo provides no data privacy guarantee.

[UCI Optical Digits](https://doi.org/10.24432/C50P49) · Alpaydin & Kaynak (1998) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
