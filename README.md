# 🍷 Wine Oracle — Wine Quality Prediction

Wine Oracle is a machine learning web application that predicts wine quality based on its physicochemical properties.

Users can enter wine characteristics through a web interface and receive a predicted quality result.

## Features

- Wine quality prediction using a trained machine learning model
- Interactive web interface
- Input preprocessing using StandardScaler
- Prediction probabilities displayed through Flask

## Tech Stack

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Backend:** Flask
- **Frontend:** HTML, CSS

## Project Structure

```text
wine_project/
├── app.py
├── requirements.txt
├── Procfile
├── wine_model.pkl
├── scaler.pkl
└── templates/
    ├── index.html
    └── result.html
```

## Run Locally

1. Clone the repository:

```bash
git clone https://github.com/Pratiksha1248/Wine-Oracle.git
cd Wine-Oracle
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
python app.py
```

4. Open `http://127.0.0.1:5000` in your browser.

## Machine Learning Model

The application uses a trained classification model along with a StandardScaler to preprocess input features before prediction.

## Author

**Pratiksha Pandey**

[GitHub](https://github.com/Pratiksha1248)
