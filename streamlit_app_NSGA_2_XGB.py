import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import numpy as np
from deap import base, creator, tools, algorithms
import warnings
from sklearn.exceptions import DataConversionWarning
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
import plotly.express as px
import pickle
from joblib import load  
from sklearn.ensemble import GradientBoostingRegressor


warnings.simplefilter(action='ignore', category=DataConversionWarning)
warnings.simplefilter(action='ignore', category=UserWarning)
np.random.seed(42)

@st.cache_data
def load_trained_model():
    model = load('XGBoost_model.joblib')  # Load the XGBoost model
    return model

@st.cache_data
def load_scaler():
    scaler = load('scaler.joblib')  # Load the scaler
    return scaler

@st.cache_data
def load_metrics():
    with open('model_metrics.pkl', 'rb') as file:
        metrics = pickle.load(file)
    return metrics



DISPLAY_NAMES = {
    'SP_NOZZLE_IN_DEGC (mean)': 'Spray Nozzle Temperature (°C)',
    'TRUEFLOWM3PERMIN(mean)': 'Gas Flow (m³/min)',
    'SP_NOZZLE_BAR(mean)': 'Spray Nozzle Pressure (bar)',
    'Metal Flow Rate (kg/min)': 'Metal Flow Rate (kg/min)'
}

feature_names = [
    'SP_NOZZLE_IN_DEGC (mean)',
    'TRUEFLOWM3PERMIN(mean)',
    'SP_NOZZLE_BAR(mean)',
    'Metal Flow Rate (kg/min)'
]


def main():
    st.title("ASL: Nozzle 1 Process Tuner")
    st.write(" ")
    metrics = load_metrics()
    # Access the XGBoost metrics
    xgboost_metrics = metrics['XGBoost']
    r2_yield = xgboost_metrics['r2_yield']
    r2_energy = xgboost_metrics['r2_energy']
    mse_yield = xgboost_metrics['mse_yield']
    mse_energy = xgboost_metrics['mse_energy']
    # Slider and text input components
    required_yield_percentage = st.slider("Required Yield (20-53µm(%))", 0, 70, 5)
    required_yield = required_yield_percentage / 100.0

    required_energy = st.slider("Required Energy (AM kWh/kg)", 1.0, 10.0, 1.0)

    # Note the BOUNDS for temperature, gas flow, pressure and metal flow rate (respectively) must be within the range specified
    BOUNDS = [(500, 600), (15, 24), (22, 28), (8, 18)]

    # Problem definition for NSGA2
    def objective(individual):
        input_data = np.array(individual).reshape(1, -1)
        input_data_scaled = scaler.transform(input_data)
        prediction = model.predict(input_data_scaled)
        obj1 = abs(prediction[0][0] - required_yield)
        obj2 = abs(prediction[0][1] - required_energy)
        return obj1, obj2
    
    if not hasattr(creator, 'FitnessMulti'):
        creator.create("FitnessMulti", base.Fitness, weights=(-1.0, -1.0))

    if not hasattr(creator, 'Individual'):
        creator.create("Individual", list, fitness=creator.FitnessMulti)

    toolbox = base.Toolbox()

    # Attribute generator
    def attr_float(bounds):
        return np.clip(np.random.uniform(bounds[0], bounds[1]), bounds[0], bounds[1])

    # Custom crossover method that respects bounds
    def bounded_cxBlend(ind1, ind2, alpha):
        for i, (x1, x2, bound) in enumerate(zip(ind1, ind2, BOUNDS)):
            gamma = (1. + 2. * alpha) * np.random.random() - alpha
            x1, x2 = x1 + gamma * (x1 - x2), x2 + gamma * (x2 - x1)
            ind1[i], ind2[i] = np.clip(x1, bound[0], bound[1]), np.clip(x2, bound[0], bound[1])
        return ind1, ind2

    def custom_mutate(ind, mu, sigma, indpb):
        for i, bound in enumerate(BOUNDS):
            if np.random.random() < indpb:
                ind[i] = np.clip(ind[i] + np.random.normal(mu, sigma), bound[0], bound[1])
        return ind,

    def create_individual():
        return creator.Individual([attr_float(bound) for bound in BOUNDS])

    toolbox.register("individualCreator", create_individual)
    toolbox.register("populationCreator", tools.initRepeat, list, toolbox.individualCreator)

    toolbox.register("evaluate", objective)
    toolbox.register("mate", bounded_cxBlend, alpha=0.5)
    toolbox.register("mutate", custom_mutate, mu=0, sigma=1, indpb=0.2)
    toolbox.register("select", tools.selNSGA2)

    # Button to execute optimization
    if st.button("Run Optimization"):
        try:
            POPULATION_SIZE = 500
            P_CROSSOVER = 0.7
            P_MUTATION = 0.02
            MAX_GENERATIONS = 100

            # Execute NSGA2
            population = toolbox.populationCreator(n=POPULATION_SIZE)
            fitnesses = list(map(toolbox.evaluate, population))
            for ind, fit in zip(population, fitnesses):
                ind.fitness.values = fit

            hof = tools.HallOfFame(POPULATION_SIZE)

            # The main loop with additional checks
            for gen in range(MAX_GENERATIONS):
                # Select the offspring
                offspring = algorithms.varOr(population, toolbox, lambda_=POPULATION_SIZE, cxpb=P_CROSSOVER, mutpb=P_MUTATION)

                # Apply bounds check
                for child in offspring:
                    for i, bound in enumerate(BOUNDS):
                        child[i] = np.clip(child[i], bound[0], bound[1])

                # Evaluate the offspring
                fitnesses = map(toolbox.evaluate, offspring)
                for ind, fit in zip(offspring, fitnesses):
                    ind.fitness.values = fit

                # Update the population using NSGA2
                population = toolbox.select(offspring + population, k=POPULATION_SIZE)
                hof.update(population)

               
            # Extract the top 3 solutions
            top_3_solutions = hof.items[:3]

            st.write("-" * 30)
            cols = st.columns(3)  # Create 3 columns

            # Display each solution in a column
            for index, (col, solution) in enumerate(zip(cols, top_3_solutions), start=1):
                with col:
                    predicted_output = model.predict(scaler.transform(np.array(solution).reshape(1, -1)))
                    st.markdown(f"##### Solution #{index}")
                    st.write("-" * 30)
                    for feature, value in zip(feature_names, solution):
                        display_name = DISPLAY_NAMES.get(feature, feature)
                        st.write(f"{display_name}: {value:.2f}")

                    predicted_yield, predicted_energy = predicted_output[0]
                    st.write(f"Predicted Yield: {predicted_yield*100:.2f}% | Required Yield: {required_yield*100:.2f}%")
                    st.write(f"Predicted Energy: {predicted_energy:.2f} | Required Energy: {required_energy:.2f}")
            
            st.write("-" * 30)  
            st.markdown("##### Model Metrics for XGBoost")
            st.write("-" * 30)        
            st.write(f"R² Score of Model for Yield: {r2_yield:.2f}")
            st.write(f"R² Score of Model for Energy: {r2_energy:.2f}")
            st.write(f"Mean Squared Error of Model for Yield: {mse_yield:.2f}")
            st.write(f"Mean Squared Error of Model for Energy: {mse_energy:.2f}")
        
            # Plotting top 20 solutions
            
            top_20_solutions = hof.items[:20]
            solution_data = []  # List to hold all solution data including yields and energies

            for solution in top_20_solutions:
                output = model.predict(scaler.transform(np.array(solution).reshape(1, -1)))
                solution_dict = {
                    "Yield (20-53µm(%))": output[0][0] * 100,  # Yield converted to percentage
                    "Energy (AM kWh/kg)": output[0][1]
                }
                # Add the parameter values to solution_dict
                for fname, sol in zip(feature_names, solution):
                    solution_dict[DISPLAY_NAMES[fname]] = sol
                
                solution_data.append(solution_dict)

            # Convert solution data to DataFrame
            solutions_df = pd.DataFrame(solution_data)
            # Generate interactive scatter plot using the DataFrame
            fig = px.scatter(
                solutions_df,
                x="Yield (20-53µm(%))",
                y="Energy (AM kWh/kg)",
                hover_data=[DISPLAY_NAMES[fname] for fname in feature_names],
                labels={"x": "Yield (20-53µm(%))", "y": "Energy (AM kWh/kg)"},
                title="Predicted Yield vs. Predicted Energy for Top Solutions"
            )
            
            fig.update_layout(
                title={
                    'text': "Predicted Yield vs. Predicted Energy for Top Solutions",
                    'y':0.9,
                    'x':0.5,
                    'xanchor': 'center',
                    'yanchor': 'top',
                    'font': {'size': 28, 'color': 'black'}
                },
                xaxis=dict(
                 title="Yield (20-53µm(%))",
                 linewidth=4  # Makes x-axis bolder
                ),
                yaxis=dict(
                 title="Energy (AM kWh/kg)",
                 linewidth=4  # Makes y-axis bolder
             )
            )
            # Make the x-axis and y-axis labels and ticks bolderfig.update_xaxes(
            fig.update_xaxes(
                title_font=dict(size=18, family='Arial, sans-serif'),  # X-axis title font settings
                tickfont=dict(family='Arial, sans-serif', size=12),    # X-axis tick font settings
                linewidth=2,                                           # Makes x-axis line bolder
                linecolor='black'                                      # X-axis line color
            )

            fig.update_yaxes(
                title_font=dict(size=18, family='Arial, sans-serif'),  # Y-axis title font settings
                tickfont=dict(family='Arial, sans-serif', size=12),    # Y-axis tick font settings
                linewidth=2,                                           # Makes y-axis line bolder
                linecolor='black'                                      # Y-axis line color
            )

            # Increase the size of the markers (points) in the scatter plot
            fig.update_traces(marker=dict(size=10, line=dict(width=2)))



            # Display the figure in Streamlit
            st.plotly_chart(fig)
            st.markdown("-" * 30)

            
        except Exception as e:
            st.error(f"An error occurred: {e}")


if __name__ == "__main__":
    model = load_trained_model()
    scaler = load_scaler()
    main()







