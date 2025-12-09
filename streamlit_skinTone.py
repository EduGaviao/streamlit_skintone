import streamlit as st
import pandas as pd
import numpy as np

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import accuracy_score, balanced_accuracy_score
import plotly.express as px

# Paleta Fitzpatrick
fitz_colors = {
    "FITZPATRICK 1": "#FBE5D6",
    "FITZPATRICK 2": "#F7C39F",
    "FITZPATRICK 3": "#F4B183",
    "FITZPATRICK 4": "#C9925B",
    "FITZPATRICK 5": "#BC7D3E",
    "FITZPATRICK 6": "#5C2E05",
}


st.set_page_config(layout="wide", page_title="Dashboard – Fototipo")
st.title("📊 Painel de Análise – Predição de Fototipo")

file = st.sidebar.file_uploader("Carregar arquivo .parquet", type=["parquet"])

if file:
    df = pd.read_parquet(file)

    #Métodos de predição avaliados
    methods = ["ITA", "ITA_SMOOTH", "STONE", "AIDA"]

    st.sidebar.subheader("Método de Predição")
    method = st.sidebar.selectbox("Escolha o método", methods)

    df["pred"] = df[method]
    df["correct"] = df["pred"] == df["FOTOTIPO"]

    fototipos_disponiveis = sorted(df.FOTOTIPO.dropna().unique().tolist())

    fototipos_sel = st.sidebar.multiselect(
        "Selecionar fototipos",
        fototipos_disponiveis,
        default=fototipos_disponiveis
    )

    filtro_acerto = st.sidebar.radio(
        "Mostrar:", ["Todos", "Apenas Acertos", "Apenas Erros"], index=0
    )

    df_f = df[df.FOTOTIPO.isin(fototipos_sel)].copy()

    if filtro_acerto == "Apenas Acertos":
        df_f = df_f[df_f.correct]
    elif filtro_acerto == "Apenas Erros":
        df_f = df_f[~df_f.correct]

    #Features disponíveis para PCA
    pca_features = [
        'ita_raw_value', 'ita_smooth_value',
        'L_mean', 'L_std', 'L_min', 'L_max',
        'a_mean', 'a_std', 'a_min', 'a_max',
        'b_mean', 'b_std', 'b_min', 'b_max',
    ]

    pca_features = [c for c in pca_features if c in df.columns]

    st.header("PCA Global")

    X = df_f[pca_features].fillna(0)

    pca = PCA(n_components=2)
    emb = pca.fit_transform(X)
    df_f['pca_x'], df_f['pca_y'] = emb[:, 0], emb[:, 1]
    exp_var_ratio = pca.explained_variance_ratio_

    st.write(f"📌 Variância: PC1 = {exp_var_ratio[0]:.3f}, PC2 = {exp_var_ratio[1]:.3f}")

    color_opt = st.selectbox(
        "Colorir por:",
        ["FOTOTIPO", "video_quality", "capture_environment",
         "hair_cover", "face_covering"]
    )

    fig = px.scatter(
        df_f, x='pca_x', y='pca_y', color=color_opt,
        opacity=0.8,
        color_discrete_map=fitz_colors if color_opt in ["FOTOTIPO", "aida_main_fitz"] else None
    )
    st.plotly_chart(fig, use_container_width=True)

    st.header("PCA por Canal")

    canais = {
        "L": [c for c in ['L_mean','L_std','L_min','L_max'] if c in df_f.columns],
        "a": [c for c in ['a_mean','a_std','a_min','a_max'] if c in df_f.columns],
        "b": [c for c in ['b_mean','b_std','b_min','b_max'] if c in df_f.columns],
    }

    for canal, cols in canais.items():
        st.subheader(f"Canal {canal.upper()}")

        if len(cols) < 2:
            st.write("Poucas variáveis para PCA.")
            continue

        Xc = df_f[cols].fillna(0)
        p_comp = PCA(n_components=2).fit_transform(Xc)
        df_f[f'pca_{canal}_x'], df_f[f'pca_{canal}_y'] = p_comp[:, 0], p_comp[:, 1]


        fig = px.scatter(
            df_f, x=f'pca_{canal}_x', y=f'pca_{canal}_y',
            color=color_opt,
            color_discrete_map=fitz_colors if color_opt in ["FOTOTIPO", "aida_main_fitz"] else None
        )
        st.plotly_chart(fig, use_container_width=True)

    st.header("Clusterização")

    cluster_method = st.selectbox(
        "Método de clusterização",
        ["KMeans", "GMM"]
    )

    Xc = df_f[pca_features].fillna(0)

    if cluster_method == "KMeans":
        k = st.slider("Número de clusters (KMeans)", 2, 12, 6)
        model = KMeans(n_clusters=k, random_state=0)
        df_f["cluster"] = model.fit_predict(Xc)

    elif cluster_method == "GMM":
        k = st.slider("Número de clusters (GMM)", 2, 12, 6)
        model = GaussianMixture(n_components=k, covariance_type="full")
        df_f["cluster"] = model.fit_predict(Xc)


    #Plot dos clusters
    fig_cluster = px.scatter(
        df_f, x="pca_x", y="pca_y", color="cluster",
        title=f"Clusters – {cluster_method}"
    )
    st.plotly_chart(fig_cluster, use_container_width=True)


    st.header("Distribuição ITA")
    ita_choice = st.selectbox("Escolher variável ITA", ['ita_raw_value','ita_smooth_value'])

    fig_hist = px.box(df_f, x='FOTOTIPO', y=ita_choice, color='FOTOTIPO',
                      color_discrete_map=fitz_colors)
    st.plotly_chart(fig_hist, use_container_width=True)

    st.header("Scatter 2D – Variáveis")

    extra_vars = [c for c in pca_features]
    col1, col2 = st.columns(2)
    eixo_x = col1.selectbox("Eixo X", extra_vars)
    eixo_y = col2.selectbox("Eixo Y", extra_vars)

    fig_manual = px.scatter(
        df_f, x=eixo_x, y=eixo_y, color=color_opt,
        color_discrete_map=fitz_colors if color_opt in ["FOTOTIPO","aida_main_fitz"] else None
    )
    st.plotly_chart(fig_manual, use_container_width=True)

    st.header("Comparação entre Métodos")

    tabela = {}
    for met in methods:
        tabela[met] = [
            accuracy_score(df_f.FOTOTIPO, df_f[met]),
            balanced_accuracy_score(df_f.FOTOTIPO, df_f[met])
        ]

    df_comp = pd.DataFrame(tabela, index=["Acc", "Balanced Acc"]).T
    st.dataframe(df_comp.style.format("{:.3f}"))

else:
    st.info("Envie um arquivo Parquet para iniciar.")
