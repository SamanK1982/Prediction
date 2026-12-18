# Real-Time Bitcoin Price Prediction with a Hybrid 2D-CNN LSTM Model

Code for the paper **"Real-Time Bitcoin Price Prediction Using Hybrid 2D-CNN LSTM Model"**, published at the 2023 9th International Conference on Web Research (ICWR), IEEE.
[Read the paper on IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/10139275/)

## Overview

The project predicts Bitcoin's next-day closing price from historical market data. Price data is collected automatically by a web-scraping module, preprocessed into fixed-length time windows, and fed to a hybrid model that combines a 2D convolutional network (to extract local patterns across features and time) with an LSTM (to model longer-term dependencies). Hyperparameters were tuned with Optuna.

The hybrid model is benchmarked against CNN, LSTM and GRU baselines, and it outperformed them on R² and MAPE:

| Metric | Hybrid 2D-CNN LSTM |
|--------|--------------------|
| R²     | 0.98166            |
| MAPE   | 0.034              |

See the paper for the full comparison.

<img src="results/tbl3.png" width="450">
<img src="results/fig4.png" width="900">

## Repository structure

| Folder / file | Contents |
|---------------|----------|
| `data/` | Web scraper (Coinbase API and Yahoo! Finance), data loading, exploration and preprocessing |
| `models/` | Model definitions: CNN, LSTM, GRU, CNN-GRU and the hybrid CNN-LSTM |
| `training/` | Training loop, grid search, Optuna tuning and evaluation |
| `results/` | Figures and metrics (`metrics.csv`, error plots, prediction charts) |
| `test.py` | Evaluates the trained models and computes metrics on the test set |

## Requirements

- Python 3.8+
- TensorFlow / Keras
- pandas, NumPy, scikit-learn
- yfinance, TA-Lib
- Optuna
- matplotlib, seaborn, plotly

```bash
pip install tensorflow pandas numpy scikit-learn yfinance TA-Lib optuna matplotlib seaborn plotly tqdm
```

Note: TA-Lib needs its C library installed first. See the [TA-Lib installation guide](https://github.com/TA-Lib/ta-lib-python#installation).

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{10139275,
  author    = {Kazeminia, Saman and Sajedi, Hedieh and Arjmand, Masoud},
  booktitle = {2023 9th International Conference on Web Research (ICWR)},
  title     = {Real-Time Bitcoin Price Prediction Using Hybrid 2D-CNN LSTM Model},
  year      = {2023},
  pages     = {173-178},
  doi       = {10.1109/ICWR57742.2023.10139275}
}
```

## Contact

Saman Kazeminia, saman_kazeminia@yahoo.com
