# 💧 Water Quality Index (WQI) Predictor

A high-performance, real-time Water Quality Index (WQI) estimation system built with Python, Scikit-Learn, and Streamlit. This application uses a Random Forest Regressor to predict the WQI based on key environmental parameters and provides a neo-brutalist interactive dashboard for data exploration.

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-%233F4F75.svg?style=for-the-badge&logo=plotly&logoColor=white)

## 🚀 Features

- **Real-time WQI Prediction**: Input water parameters like pH, Dissolved Oxygen, BOD, etc., to get an instant WQI score.
- **Machine Learning Powered**: Driven by a Random Forest Regressor trained on historical water quality data.
- **Neo-Brutalist Dashboard**: A high-contrast, interactive UI with support for both Light and Dark modes.
- **Key Driver Analysis**: Understand which parameters are most significantly impacting the water quality.
- **Regional Mapping**: Geospatial visualization of average water quality across different Indian states.
- **Unit Conversions**: Built-in support for different units (e.g., Celsius vs Fahrenheit, µS/cm vs mS/cm).

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **Machine Learning**: [Scikit-Learn](https://scikit-learn.org/) (Random Forest)
- **Data Manipulation**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Visualization**: [Plotly Express](https://plotly.com/python/plotly-express/)
- **Environment**: Python 3.9+

## 📋 Water Parameters Tracked

The model focuses on 6 critical drivers of water health:
1. **pH**: Measure of acidity/alkalinity.
2. **Temperature**: Impacts dissolved oxygen levels.
3. **Dissolved Oxygen (DO)**: Vital for aquatic life survival.
4. **Conductivity**: Measures dissolved salts and inorganic materials.
5. **BOD (Biochemical Oxygen Demand)**: Indicates organic pollution levels.
6. **Nitrate**: Nutrient levels that can lead to algal blooms.

## ⚙️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/plasmaDestroyer/WQ-analysis.git
   cd WQ-analysis
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare the data**:
   Ensure `clean_data.csv` is present in the root directory. If not, run the `wqi-model.ipynb` notebook to generate it.

5. **Run the App**:
   ```bash
   streamlit run app.py
   ```

## 📊 WQI Classification Reference

| WQI Range | Classification | Status |
|-----------|----------------|--------|
| 0 - 25    | Excellent      | Healthy|
| 26 - 50   | Good           | Stable |
| 51 - 75   | Poor           | Watch  |
| 76 - 100  | Very Poor      | Caution|
| > 100     | Unsuitable     | Danger |

## 👤 Author

**Satyx Singh**
- GitHub: [@plasmaDestroyer](https://github.com/plasmaDestroyer)

---
*Note: This tool is for estimation purposes based on historical trends and should not be used as the sole source for critical environmental safety decisions.*
