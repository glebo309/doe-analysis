# DoE Analysis Tool

A Streamlit web application for designing and analyzing experiments using classical Design of Experiments (DoE) methodologies.

## Features

**Experimental Design Generation**
- Full Factorial -- tests all combinations of factor levels
- Central Composite Design (CCD) -- efficient for fitting quadratic models with factorial, axial, and center points
- Box-Behnken Design -- efficient quadratic design for 3+ factors without extreme corners

**Analysis**
- Linear and quadratic regression modeling
- R-squared and RMSE metrics
- Main effects plots
- Interaction plots between parameter pairs
- 3D response surface visualization (for two-factor models)
- Identification of optimal conditions from observed data

**Data Management**
- Define parameters with custom ranges, levels, and units
- Enter results manually, via CSV upload, or by pasting from a spreadsheet
- Save and load projects as JSON files
- Export design matrices and analysis results to CSV

## Requirements

- Python 3.8+
- streamlit
- pandas
- numpy
- plotly
- scikit-learn

## Installation

```
pip install streamlit pandas numpy plotly scikit-learn
```

## Usage

```
streamlit run doe_app.py
```

The app opens in your browser with four tabs:

1. **Define Parameters** -- set up experimental factors with names, ranges, levels, and units
2. **Generate Design** -- choose a design type and generate the experiment matrix
3. **Enter Results** -- input measured response values
4. **Analysis** -- run regression, view effects plots, and explore response surfaces

## License

MIT
