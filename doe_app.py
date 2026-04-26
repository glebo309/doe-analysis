import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from itertools import combinations, product
from datetime import datetime
from io import StringIO

st.set_page_config(page_title="DoE Analysis Tool", layout="wide")

# Initialize session state
if 'parameters' not in st.session_state:
    st.session_state.parameters = []
if 'design_matrix' not in st.session_state:
    st.session_state.design_matrix = None
if 'results_data' not in st.session_state:
    st.session_state.results_data = None
if 'response_name' not in st.session_state:
    st.session_state.response_name = "Response"

def save_project():
    """Save current project state to JSON"""
    project_data = {
        'parameters': st.session_state.parameters,
        'design_matrix': st.session_state.design_matrix.to_dict() if st.session_state.design_matrix is not None else None,
        'results_data': st.session_state.results_data.to_dict() if st.session_state.results_data is not None else None,
        'response_name': st.session_state.response_name,
        'timestamp': datetime.now().isoformat()
    }
    return json.dumps(project_data, indent=2)

def load_project(json_data):
    """Load project state from JSON"""
    try:
        project_data = json.loads(json_data)
        st.session_state.parameters = project_data['parameters']
        
        # Properly reconstruct DataFrames from dict
        if project_data['design_matrix'] is not None:
            st.session_state.design_matrix = pd.DataFrame(project_data['design_matrix'])
        else:
            st.session_state.design_matrix = None
            
        if project_data['results_data'] is not None:
            st.session_state.results_data = pd.DataFrame(project_data['results_data'])
        else:
            st.session_state.results_data = None
            
        st.session_state.response_name = project_data.get('response_name', 'Response')
        
        # Add a flag to indicate successful load
        st.session_state.project_loaded = True
        
        return True
    except Exception as e:
        st.error(f"Error loading project: {str(e)}")
        return False

def generate_full_factorial(parameters):
    """Generate a full factorial design"""
    levels = []
    names = []
    for param in parameters:
        names.append(param['name'])
        levels.append(np.linspace(param['min'], param['max'], param['levels']))
    
    combinations_list = list(product(*levels))
    df = pd.DataFrame(combinations_list, columns=names)
    df.insert(0, 'Run', range(1, len(df) + 1))
    return df

def generate_central_composite(parameters):
    """Generate a central composite design (CCD)"""
    n_factors = len(parameters)
    names = [p['name'] for p in parameters]
    
    factorial_points = []
    for combo in product([-1, 1], repeat=n_factors):
        factorial_points.append(combo)
    
    alpha = 2 ** (n_factors / 4)
    axial_points = []
    for i in range(n_factors):
        point_pos = [0] * n_factors
        point_pos[i] = alpha
        axial_points.append(tuple(point_pos))
        point_neg = [0] * n_factors
        point_neg[i] = -alpha
        axial_points.append(tuple(point_neg))
    
    center_points = [tuple([0] * n_factors)] * 3
    all_points = factorial_points + axial_points + center_points
    
    actual_points = []
    for point in all_points:
        actual_point = []
        for i, val in enumerate(point):
            param = parameters[i]
            center = (param['max'] + param['min']) / 2
            half_range = (param['max'] - param['min']) / 2
            actual_val = center + val * half_range / alpha if abs(val) > 1 else center + val * half_range
            actual_point.append(actual_val)
        actual_points.append(actual_point)
    
    df = pd.DataFrame(actual_points, columns=names)
    df.insert(0, 'Run', range(1, len(df) + 1))
    return df

def generate_box_behnken(parameters):
    """Generate a Box-Behnken design"""
    if len(parameters) < 3:
        st.error("Box-Behnken design requires at least 3 factors")
        return None
    
    n_factors = len(parameters)
    names = [p['name'] for p in parameters]
    points = []
    
    for i, j in combinations(range(n_factors), 2):
        for combo in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            point = [0] * n_factors
            point[i] = combo[0]
            point[j] = combo[1]
            points.append(point)
    
    for _ in range(3):
        points.append([0] * n_factors)
    
    actual_points = []
    for point in points:
        actual_point = []
        for i, val in enumerate(point):
            param = parameters[i]
            center = (param['max'] + param['min']) / 2
            half_range = (param['max'] - param['min']) / 2
            actual_val = center + val * half_range
            actual_point.append(actual_val)
        actual_points.append(actual_point)
    
    df = pd.DataFrame(actual_points, columns=names)
    df.insert(0, 'Run', range(1, len(df) + 1))
    return df

def fit_model(X, y, model_type='linear'):
    """Fit regression model to data"""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    if model_type == 'linear':
        model = LinearRegression()
        model.fit(X_scaled, y)
        y_pred = model.predict(X_scaled)
        
    elif model_type == 'quadratic':
        X_quad = X_scaled.copy()
        
        for i in range(X_scaled.shape[1]):
            X_quad = np.column_stack([X_quad, X_scaled[:, i]**2])
        
        for i in range(X_scaled.shape[1]):
            for j in range(i+1, X_scaled.shape[1]):
                X_quad = np.column_stack([X_quad, X_scaled[:, i] * X_scaled[:, j]])
        
        model = LinearRegression()
        model.fit(X_quad, y)
        y_pred = model.predict(X_quad)
    
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    
    return model, scaler, y_pred, r2, rmse

st.title("Design of Experiments (DoE) Analysis Tool")
st.markdown("---")

with st.sidebar:
    st.header("Project Management")
    
    # Save project
    if st.button("Save Project"):
        project_json = save_project()
        st.download_button(
            label="Download Project File",
            data=project_json,
            file_name=f"doe_project_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
    
    # Load project
    st.subheader("Load Project")
    uploaded_file = st.file_uploader("Upload project JSON file", type=['json'])
    
    if uploaded_file is not None:
        # Read immediately when file is uploaded
        if 'last_uploaded_file' not in st.session_state or st.session_state.last_uploaded_file != uploaded_file.name:
            json_data = uploaded_file.read().decode()
            if load_project(json_data):
                st.session_state.last_uploaded_file = uploaded_file.name
                st.success("✅ Project loaded successfully! Data is now available.")
                st.info("Navigate to the tabs to see your loaded data.")
            else:
                st.error("Failed to load project")
    
    st.markdown("---")
    st.subheader("Quick Actions")
    if st.button("Clear All Data"):
        st.session_state.parameters = []
        st.session_state.design_matrix = None
        st.session_state.results_data = None
        if 'last_uploaded_file' in st.session_state:
            del st.session_state.last_uploaded_file
        st.rerun()

tab1, tab2, tab3, tab4 = st.tabs(["1. Define Parameters", "2. Generate Design", "3. Enter Results", "4. Analysis"])

with tab1:
    st.header("Define Experimental Parameters")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Add New Parameter")
        with st.form("add_parameter"):
            param_name = st.text_input("Parameter Name", placeholder="e.g., Temperature, pH, Substrate Concentration")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                param_min = st.number_input("Minimum Value", value=0.0, format="%.4f")
            with col_b:
                param_max = st.number_input("Maximum Value", value=100.0, format="%.4f")
            with col_c:
                param_levels = st.number_input("Number of Levels", min_value=2, max_value=10, value=3)
            
            param_unit = st.text_input("Unit (optional)", placeholder="e.g., °C, mM, μL")
            
            if st.form_submit_button("Add Parameter"):
                if param_name:
                    st.session_state.parameters.append({
                        'name': param_name,
                        'min': param_min,
                        'max': param_max,
                        'levels': param_levels,
                        'unit': param_unit
                    })
                    st.success(f"Added parameter: {param_name}")
                    st.rerun()
                else:
                    st.error("Please enter a parameter name")
    
    with col2:
        st.subheader("Current Parameters")
        if st.session_state.parameters:
            for idx, param in enumerate(st.session_state.parameters):
                with st.container():
                    st.text(f"{param['name']}")
                    st.caption(f"Range: {param['min']} - {param['max']} {param['unit']}")
                    st.caption(f"Levels: {param['levels']}")
                    if st.button("Remove", key=f"remove_{idx}"):
                        st.session_state.parameters.pop(idx)
                        st.rerun()
                st.markdown("---")
        else:
            st.info("No parameters defined yet")

with tab2:
    st.header("Generate Experimental Design")
    
    if not st.session_state.parameters:
        st.warning("Please define parameters in Tab 1 first")
    else:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            design_type = st.selectbox(
                "Design Type",
                ["Full Factorial", "Central Composite Design (CCD)", "Box-Behnken Design"]
            )
            
            st.markdown("### Design Information")
            if design_type == "Full Factorial":
                st.info("Tests all combinations of all factor levels. Provides complete information but can be large.")
            elif design_type == "Central Composite Design (CCD)":
                st.info("Efficient for quadratic models. Includes factorial, axial, and center points.")
            else:
                st.info("Efficient for quadratic models with 3+ factors. No extreme corner points.")
            
            if st.button("Generate Design Matrix", type="primary"):
                if design_type == "Full Factorial":
                    st.session_state.design_matrix = generate_full_factorial(st.session_state.parameters)
                elif design_type == "Central Composite Design (CCD)":
                    st.session_state.design_matrix = generate_central_composite(st.session_state.parameters)
                else:
                    st.session_state.design_matrix = generate_box_behnken(st.session_state.parameters)
                
                if st.session_state.design_matrix is not None:
                    st.success(f"Generated {len(st.session_state.design_matrix)} experiments")
                    st.rerun()
        
        with col2:
            if st.session_state.design_matrix is not None:
                st.subheader("Design Matrix")
                st.dataframe(st.session_state.design_matrix, use_container_width=True, height=400)
                
                csv = st.session_state.design_matrix.to_csv(index=False)
                st.download_button(
                    label="Download Design Matrix (CSV)",
                    data=csv,
                    file_name=f"design_matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

with tab3:
    st.header("Enter Experimental Results")
    
    if st.session_state.design_matrix is None:
        st.warning("Please generate a design matrix in Tab 2 first")
    else:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            # Store previous response name to detect changes
            prev_response_name = st.session_state.response_name
            
            response_name = st.text_input("Response Variable Name", value=st.session_state.response_name)
            
            # If response name changed, update the column in results_data
            if response_name != prev_response_name and st.session_state.results_data is not None:
                if prev_response_name in st.session_state.results_data.columns:
                    st.session_state.results_data.rename(columns={prev_response_name: response_name}, inplace=True)
            
            st.session_state.response_name = response_name
            
            response_unit = st.text_input("Response Unit (optional)", placeholder="e.g., U/mL, %")
            
            st.markdown("### Data Entry Options")
            entry_method = st.radio("Choose method:", ["Manual Entry", "Upload CSV", "Paste Data"])
        
        with col2:
            if entry_method == "Manual Entry":
                st.subheader("Enter Results")
                
                # Initialize results dataframe if not exists or ensure response column exists
                if st.session_state.results_data is None:
                    st.session_state.results_data = st.session_state.design_matrix.copy()
                    st.session_state.results_data[response_name] = np.nan
                elif response_name not in st.session_state.results_data.columns:
                    st.session_state.results_data[response_name] = np.nan
                
                edited_df = st.data_editor(
                    st.session_state.results_data,
                    use_container_width=True,
                    height=400,
                    disabled=['Run'] + [p['name'] for p in st.session_state.parameters]
                )
                
                if st.button("Save Results"):
                    st.session_state.results_data = edited_df
                    st.success("Results saved!")
                
            elif entry_method == "Upload CSV":
                uploaded_results = st.file_uploader("Upload CSV with results", type=['csv'])
                if uploaded_results is not None:
                    try:
                        results_df = pd.read_csv(uploaded_results)
                        st.session_state.results_data = results_df
                        st.success("Results loaded successfully!")
                        st.dataframe(results_df, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error loading file: {str(e)}")
            
            else:
                st.subheader("Paste Results")
                st.caption("Paste data from Excel (tab-separated) or CSV")
                pasted_data = st.text_area("Paste your data here", height=300)
                
                if st.button("Process Pasted Data"):
                    if pasted_data:
                        try:
                            if '\t' in pasted_data:
                                results_df = pd.read_csv(StringIO(pasted_data), sep='\t')
                            else:
                                results_df = pd.read_csv(StringIO(pasted_data))
                            
                            st.session_state.results_data = results_df
                            st.success("Data processed successfully!")
                            st.dataframe(results_df, use_container_width=True)
                        except Exception as e:
                            st.error(f"Error processing data: {str(e)}")

with tab4:
    st.header("Data Analysis")
    
    if st.session_state.results_data is None:
        st.warning("Please enter results in Tab 3 first")
    else:
        response_col = st.session_state.response_name
        if response_col not in st.session_state.results_data.columns:
            st.error(f"Response column '{response_col}' not found in data")
        else:
            data_clean = st.session_state.results_data.dropna(subset=[response_col])
            
            if len(data_clean) == 0:
                st.warning("No complete data rows found. Please enter response values.")
            else:
                st.success(f"Analyzing {len(data_clean)} complete experiments")
                
                st.subheader("Summary Statistics")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Mean", f"{data_clean[response_col].mean():.3f}")
                with col2:
                    st.metric("Std Dev", f"{data_clean[response_col].std():.3f}")
                with col3:
                    st.metric("Min", f"{data_clean[response_col].min():.3f}")
                with col4:
                    st.metric("Max", f"{data_clean[response_col].max():.3f}")
                
                st.markdown("---")
                
                st.subheader("Regression Analysis")
                
                model_type = st.selectbox("Model Type", ["linear", "quadratic"])
                
                param_names = [p['name'] for p in st.session_state.parameters]
                X = data_clean[param_names].values
                y = data_clean[response_col].values
                
                model, scaler, y_pred, r2, rmse = fit_model(X, y, model_type)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("R² Score", f"{r2:.4f}")
                with col2:
                    st.metric("RMSE", f"{rmse:.4f}")
                
                st.subheader("Model Fit")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=y, y=y_pred, mode='markers', name='Predictions',
                                        marker=dict(size=10, color='blue')))
                fig.add_trace(go.Scatter(x=[y.min(), y.max()], y=[y.min(), y.max()],
                                        mode='lines', name='Perfect Fit',
                                        line=dict(color='red', dash='dash')))
                fig.update_layout(
                    xaxis_title=f"Actual {response_col}",
                    yaxis_title=f"Predicted {response_col}",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
                
                st.subheader("Main Effects")
                
                n_params = len(param_names)
                cols_per_row = 2
                n_rows = (n_params + cols_per_row - 1) // cols_per_row
                
                for row in range(n_rows):
                    cols = st.columns(cols_per_row)
                    for col_idx in range(cols_per_row):
                        param_idx = row * cols_per_row + col_idx
                        if param_idx < n_params:
                            param_name = param_names[param_idx]
                            with cols[col_idx]:
                                grouped = data_clean.groupby(param_name)[response_col].mean().reset_index()
                                
                                fig = px.line(grouped, x=param_name, y=response_col,
                                            markers=True)
                                fig.update_layout(
                                    title=f"Effect of {param_name}",
                                    height=300,
                                    showlegend=False
                                )
                                st.plotly_chart(fig, use_container_width=True)
                
                if n_params >= 2:
                    st.subheader("Interaction Plots")
                    
                    param_pairs = list(combinations(range(n_params), 2))
                    
                    for i in range(0, len(param_pairs), 2):
                        cols = st.columns(2)
                        for col_idx in range(2):
                            if i + col_idx < len(param_pairs):
                                p1_idx, p2_idx = param_pairs[i + col_idx]
                                p1_name = param_names[p1_idx]
                                p2_name = param_names[p2_idx]
                                
                                with cols[col_idx]:
                                    fig = px.scatter(data_clean, x=p1_name, y=p2_name,
                                                    color=response_col,
                                                    size=response_col,
                                                    color_continuous_scale='Viridis')
                                    fig.update_layout(
                                        title=f"{p1_name} vs {p2_name}",
                                        height=350
                                    )
                                    st.plotly_chart(fig, use_container_width=True)
                
                if n_params == 2:
                    st.subheader("Response Surface")
                    
                    p1_range = np.linspace(X[:, 0].min(), X[:, 0].max(), 30)
                    p2_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 30)
                    p1_grid, p2_grid = np.meshgrid(p1_range, p2_range)
                    
                    X_grid = np.column_stack([p1_grid.ravel(), p2_grid.ravel()])
                    X_grid_scaled = scaler.transform(X_grid)
                    
                    if model_type == 'quadratic':
                        X_grid_quad = X_grid_scaled.copy()
                        for i in range(X_grid_scaled.shape[1]):
                            X_grid_quad = np.column_stack([X_grid_quad, X_grid_scaled[:, i]**2])
                        for i in range(X_grid_scaled.shape[1]):
                            for j in range(i+1, X_grid_scaled.shape[1]):
                                X_grid_quad = np.column_stack([X_grid_quad, X_grid_scaled[:, i] * X_scaled[:, j]])
                        y_grid = model.predict(X_grid_quad)
                    else:
                        y_grid = model.predict(X_grid_scaled)
                    
                    z_grid = y_grid.reshape(p1_grid.shape)
                    
                    fig = go.Figure(data=[go.Surface(x=p1_grid, y=p2_grid, z=z_grid,
                                                     colorscale='Viridis')])
                    fig.update_layout(
                        scene=dict(
                            xaxis_title=param_names[0],
                            yaxis_title=param_names[1],
                            zaxis_title=response_col
                        ),
                        height=600
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                st.subheader("Optimization")
                
                best_idx = data_clean[response_col].idxmax()
                best_result = data_clean.loc[best_idx]
                
                st.success(f"Best observed result: {best_result[response_col]:.3f}")
                
                st.write("Optimal conditions:")
                for param_name in param_names:
                    st.write(f"- **{param_name}**: {best_result[param_name]:.3f}")
                
                st.markdown("---")
                st.subheader("Export Analysis")
                
                results_export = data_clean.copy()
                results_export['Predicted'] = y_pred
                results_export['Residual'] = y - y_pred
                
                csv_export = results_export.to_csv(index=False)
                st.download_button(
                    label="Download Analysis Results (CSV)",
                    data=csv_export,
                    file_name=f"doe_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

st.markdown("---")
st.caption("DoE Analysis Tool - Design and analyze your experiments efficiently")