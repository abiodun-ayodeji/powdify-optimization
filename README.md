# Powdify: Gas Atomization Process Optimization App

This app optimizes the gas atomization process to achieve target powder yield and energy efficiency using machine learning and evolutionary algorithms.

## Overview

•	Implements a random forest regression model to predict powder yield and energy usage from process parameters  
• Tunes the model parameters (nozzle temperature, gas flow, nozzle pressure, metal flow rate) to meet specified targets using the NSGA-II algorithm  
•	Provides an interactive interface to set target yield and energy and run the optimization  
•	Displays the top solutions ranked by closeness to targets on the Pareto front  
•	Shows model metrics and interactive plots of solution space


## Key Features 🌟

•	Scalable ML model trained on real-world and synthetic data  
• Multi-objective optimization with NSGA-II  
• Bounded, customized genetic operators respecting process constraints  
• Interactive sliders to set yield and energy targets  
• Visualization of top solutions and solution space 

## Getting Started

The app is built with Streamlit and uses common Python data science libraries like Pandas, Scikit-learn, and DEAP. 

To run locally:

```
pip install -r requirements.txt
streamlit run app.py
```

Input target yield and energy levels and click "Run Optimization" to find optimal parameters.

## Future Work

• Deploy optimized model to the production environment  
• Expand features and tune hyperparameters to improve model accuracy  
• Add user login and ability to save optimization runs  
• Integrate with real-time process data

