import streamlit as st
import joblib
import pandas as pd
import json
from pathlib import Path
import plotly.graph_objects as go

# --- Configuration page ---
st.set_page_config(page_title="🎓 Prédiction Décrochage", layout="wide")

# --- En-tête avec logos ---
col1, col2, col3 = st.columns([1, 8, 1])
with col1:
    st.image("images/CNTE.png", width=250)
with col3:
    st.image("images/min.png", width=150)

# --- Chargement artefacts ---
model_dir = Path("model")

@st.cache_resource
def load_artefacts():
    with open(model_dir / "features_metadata.json", "r", encoding='utf-8') as f:
        metadata = json.load(f)
    model = joblib.load(model_dir / "modele_decrochage.joblib")
    scaler = joblib.load(model_dir / "preprocesseur.joblib") if (model_dir / "preprocesseur.joblib").exists() else None
    return model, metadata, scaler

model, metadata, scaler = load_artefacts()

# --- Styles CSS personnalisés ---
st.markdown("""
    <style>
        .stRadio > div {flex-direction:row !important;}
        .stRadio label {margin-right: 15px !important;}
        .feature-label {font-weight: bold !important; color: #1f77b4 !important;}
        .form-container {
            background-color: #f5f5f5;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        .reset-btn {
            background-color: #ff4b4b !important;
            color: white !important;
            border: none !important;
        }
        .reset-btn:hover {
            background-color: #ff0000 !important;
        }
          /* Titre de l'expander */
        .streamlit-expanderHeader {
            font-size: 22px !important;
            font-weight: bold !important;
            color: #2c3e50 !important;
        }

        /* Tableau historique */
        .history-table {
            font-size: 18px !important;
            font-weight: bold !important;
            color: #34495e !important;
        }
    </style>
""", unsafe_allow_html=True)

# --- Création formulaire dynamique ---
def create_input(feature, config):
    # Style personnalisé pour le label
    display_name = f"<span class='feature-label'>{config['display_name']}</span>"
    st.markdown(display_name, unsafe_allow_html=True)
    
    if config['type'] == 'bool':
        return st.radio("", config['options'], horizontal=True, key=feature, index=None)
    elif config['type'] == 'percentage':
        return st.number_input("", min_value=float(config['min']), max_value=float(config['max']), 
                             step=float(config['step']), key=feature, format="%.2f", value=None)
    elif config['type'] == 'encoded_categorical':
        if config.get('display') == 'radio':
            selected = st.radio("", config['values'], horizontal=True, key=feature, index=None)
        else:
            selected = st.selectbox("", config['values'], key=feature, index=None)
        return config['mapping'][selected] if selected is not None else None
    elif config['type'] in ['int', 'float']:
        step_val = int(config['step']) if config['type'] == 'int' else float(config['step'])
        min_val = int(config['min']) if config['type'] == 'int' else float(config['min'])
        max_val = int(config['max']) if config['type'] == 'int' else float(config['max'])
        return st.number_input("", min_value=min_val, max_value=max_val, step=step_val, key=feature, value=None)
    else:
        return st.text_input("", key=feature, value="")

# --- Gauge graphique ---
def draw_gauge(value: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value * 100,
        number={'suffix': "%"},
        delta={'reference': 50, 'increasing': {'color': "red"}, 'decreasing': {'color': "green"}},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "red" if value > 0.5 else "green"},
            'steps': [
                {'range': [0, 50], 'color': 'lightgreen'},
                {'range': [50, 100], 'color': 'lightcoral'}
            ],
            'threshold': {'line': {'color': "black", 'width': 4}, 'thickness': 0.75, 'value': 50}
        },
        title={'text': "Probabilité de décrochage", 'font': {'size': 18}}
    ))
    fig.update_layout(height=300, margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

# --- Historique ---
if "history" not in st.session_state:
    st.session_state.history = []

def add_to_history(inputs, proba):
    record = inputs.copy()
    # Conversion des valeurs booléennes pour l'affichage
    for feature, config in metadata['features'].items():
        if config['type'] == 'bool':
            record[feature] = "Oui" if record[feature] == config['options'][1] else "Non"
    record["Probabilité (%)"] = round(proba * 100, 1)
    st.session_state.history.append(record)

def show_history():
    if not st.session_state.history:
        st.info("Aucune prédiction enregistrée.")
        return None
    else:
        df_hist = pd.DataFrame(st.session_state.history)
        st.dataframe(df_hist.style.format("{:.1f}", subset=["Probabilité (%)"]))
        return df_hist

# --- Formulaire ---
st.title("🎓 Prédiction du Risque de Décrochage Scolaire")

# Conteneur gris pour le formulaire
with st.container():
    st.markdown('<div class="form-container">', unsafe_allow_html=True)
    
    # Utiliser une clé fixe pour le formulaire
    form_key = "student_form"
    
    with st.form(key=form_key, clear_on_submit=False):
        inputs = {}
        cols = st.columns(2)
        for i, feature in enumerate(metadata['features']):
            with cols[i % 2]:
                inputs[feature] = create_input(feature, metadata['features'][feature])
        
        col1, col2 = st.columns([4, 1])
        with col1:
            submitted = st.form_submit_button("🔍 Prédire le risque de décrochage")
        with col2:
            reset_clicked = st.form_submit_button("🔄 Réinitialiser", help="Vider tous les champs du formulaire")
    
    st.markdown('</div>', unsafe_allow_html=True)

# Gérer la réinitialisation
if reset_clicked:
    for feature in list(st.session_state.keys()):
        if feature in metadata['features']:
            del st.session_state[feature]  # delete key instead of modifying it
    st.rerun()

# --- Prédiction ---
if submitted and not reset_clicked:
    try:
        # Vérification des champs obligatoires
        missing_fields = [feature for feature, value in inputs.items() if value is None or value == ""]
        if missing_fields:
            st.error(f"⚠️ Veuillez remplir tous les champs obligatoires : {', '.join(missing_fields)}")
            st.stop()
        
        # Conversion des valeurs booléennes
        for feature, config in metadata['features'].items():
            if config['type'] == 'bool':
                inputs[feature] = inputs[feature] == config['options'][1]
        
        df = pd.DataFrame([[inputs[feature] for feature in metadata['features']]],
                         columns=metadata['features'].keys())

        # Conversion des types de données
        for feature, config in metadata['features'].items():
            if config['type'] == 'bool':
                df[feature] = df[feature].astype(int)
            elif config['type'] in ['int', 'encoded_categorical']:
                df[feature] = df[feature].astype(int)
            elif config['type'] == 'percentage':
                df[feature] = df[feature].astype(float) / 100.0
            elif config['type'] == 'float':
                df[feature] = df[feature].astype(float)

        # Prédiction
        if scaler is not None:
            df_scaled = scaler.transform(df)
            proba = model.predict_proba(df_scaled)[0][1]
        else:
            proba = model.predict_proba(df)[0][1]

        # Affichage des résultats
        draw_gauge(proba)
        
        # Message personnalisé selon le niveau de risque
        risk_level = "élevé" if proba > 0.7 else "modéré" if proba > 0.5 else "faible"
        
        if proba > 0.5:
            st.error(f"""
            🔴 **RISQUE DE DÉCROCHAGE {risk_level.upper()}**  
            **Probabilité**: {proba:.1%}  
            **Recommandation**: Une intervention ciblée est recommandée pour cet élève.
            """)
        else:
            st.success(f"""
            🟢 **RISQUE DE DÉCROCHAGE {risk_level.upper()}**  
            **Probabilité**: {proba:.1%}  
            **Recommandation**: Situation normale, poursuivre le suivi régulier.
            """)

        add_to_history(inputs, proba)

    except Exception as e:
        st.error(f"Une erreur est survenue lors de la prédiction : {str(e)}")

# --- Historique ---
with st.expander("📜 Historique des prédictions", expanded=False):
    df_hist = show_history()
    if df_hist is not None:
        col1, col2 = st.columns([1, 1])
        with col1:
            # Conversion des valeurs booléennes pour l'export CSV
            csv_df = df_hist.copy()
            for feature, config in metadata['features'].items():
                if config['type'] == 'bool':
                    csv_df[feature] = csv_df[feature].apply(lambda x: "TRUE" if x == "Oui" else "FALSE")
            
            csv_data = csv_df.to_csv(index=False, sep=';').encode('utf-8')
            st.download_button(
                "📥 Exporter en CSV", 
                data=csv_data, 
                file_name="historique_predictions.csv", 
                mime="text/csv",
                help="Les valeurs booléennes sont exportées en TRUE/FALSE"
            )
        with col2:
            if st.button("🗑️ Vider l'historique", help="Supprimer toutes les prédictions enregistrées"):
                st.session_state.history.clear()
                st.experimental_rerun()
# Section rapport Power BI avec toggle
show_powerbi = st.checkbox("Afficher le rapport Power BI")

if show_powerbi:
    powerbi_url = "https://app.powerbi.com/view?r=eyJrIjoiNGUwZTAzMTYtZDgyZC00NzVkLWE3NDMtYmM4NDZhYjliYTY2IiwidCI6ImRiZDY2NjRkLTRlYjktNDZlYi05OWQ4LTVjNDNiYTE1M2M2MSIsImMiOjl9"
    st.markdown("### Rapport Power BI")
    st.components.v1.iframe(src=powerbi_url, width=1200, height=900)