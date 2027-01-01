# Trajectory predictor

The Streamlit app uses your trained LSTM to predict position 11 from 10 observed X/Y positions. The ZIP includes your model and fitted scaler. Extract all files together before running the app.

## Run on Windows

Install 64-bit Python 3.12 if needed. In File Explorer, open the extracted folder containing `app.py`, type `cmd` in the address bar and press Enter. Run these commands one line at a time.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

If Python 3.12 is available as `python` instead of `py`, use `python -m venv .venv` for the first command. TensorFlow is a large download. After the first installation, only the last command is needed. Open the local URL printed by Streamlit if your browser does not open automatically. Press Ctrl+C in the terminal to stop the app.

## Run on macOS or Linux

From the extracted directory, use a Python 3.12 environment.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Try a prediction

- **Example** generates a straight path from a starting position and a constant change per step. With the initial settings, the model predicts approximately (14.031, 9.503). The actual point is (14, 10), giving a distance error of about 0.498 coordinate units.
- **Manual** lets you edit ten raw X/Y pairs in chronological order. Press Enter after a change to refresh the prediction.
- **CSV** accepts the included `example.csv` or your own data. Give each trajectory 10 positions and optionally an 11th for evaluation. Use `x,y` columns in chronological order for a single path. For multiple paths, add `trajectory_id`. An optional numeric `time` column sorts the rows within each path. Positions should be evenly spaced in time.

The model uses the original coordinate units and the same time step as the training data. Use unscaled numbers. The app applies the saved MinMaxScaler to the ten pairs, reshapes the data to (1, 10, 2), runs the LSTM, then converts the two outputs back to the original scale. If provided, point 11 is used only for the chart and distance error. A single error describes that example, not overall model performance.

Keep the model and scaler next to `app.py`. The code accepts either `trajectory_lstm_model (1).h5` or `trajectory_lstm_model.h5`. Use only model files and pickles you trust.
