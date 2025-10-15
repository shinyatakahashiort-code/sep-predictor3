import streamlit as st
import joblib
import numpy as np
import pandas as pd
import json
import plotly.graph_objects as go
from datetime import datetime
import os

# ページ設定
st.set_page_config(
    page_title="Pediatric SE_p Prediction System | 小児SE_p予測システム",
    page_icon="👶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 言語設定の辞書
TRANSLATIONS = {
    'ja': {
        'title': '👶 小児のSE_p予測システム',
        'language': '言語 / Language',
        'patient_info': '📋 患者情報入力',
        'basic_info': '基本情報',
        'patient_id': '患者ID',
        'patient_id_placeholder': '例: P12345',
        'age': '年齢 (歳)',
        'age_help': '小児患者の年齢を入力してください',
        'gender': '性別',
        'female': '女性',
        'male': '男性',
        'eye_side': '測定眼',
        'right_eye': '右眼',
        'left_eye': '左眼',
        'measurements': '眼科測定値',
        'k_avg': 'K(AVG) - 角膜曲率平均',
        'k_avg_help': '角膜曲率の平均値',
        'al': 'AL - 眼軸長 (mm)',
        'al_help': '眼軸長の測定値',
        'lt': 'LT - 水晶体厚 (mm)',
        'lt_help': '水晶体の厚さ',
        'acd': 'ACD - 前房深度 (mm)',
        'acd_help': '前房の深さ',
        'predict_button': '🔍 予測実行',
        'prediction_results': '📊 予測結果',
        'mlp_title': '🤖 MLP予測 (最高性能モデル)',
        'ensemble_title': '📊 アンサンブル平均 (10モデル)',
        'performance_metrics': '性能指標:',
        'prediction_diff': '💡 **予測値の差:**',
        'strong_myopia': '⚠️ 強い近視傾向',
        'mild_myopia': '📊 軽度近視傾向',
        'good_range': '✅ 良好な範囲',
        'hyperopia': '⚠️ 遠視傾向',
        'all_models_detail': '📋 全モデルの予測値詳細',
        'model': 'モデル',
        'prediction_value': '予測値 (D)',
        'distribution_title': '全モデルの予測値分布',
        'input_summary': '📝 入力データサマリー',
        'item': '項目',
        'value': '値',
        'save_result': '💾 結果を保存',
        'save_success': '✅ 予測結果を保存しました!',
        'input_instruction': '👈 左のサイドバーから患者情報を入力し、「予測実行」ボタンをクリックしてください。',
        'mlp_info': '🤖 MLPモデル',
        'mlp_desc1': '最高性能の単一モデル',
        'mlp_desc2': 'ニューラルネットワーク',
        'ensemble_info': '📊 アンサンブル平均',
        'ensemble_desc1': '10モデルの平均予測',
        'ensemble_desc2': '安定性重視',
        'batch_prediction': '📊 バッチ予測 (複数患者)',
        'upload_excel': 'Excelファイルをアップロード',
        'data_loaded': '✅ {count}件のデータを読み込みました',
        'batch_predict_button': '🚀 バッチ予測実行',
        'download_results': '📥 結果をダウンロード',
        'error': 'エラー: {error}',
        'footer_title': '小児のSE_p予測システム v1.0',
        'footer_desc': '👶 2つのモデル(MLP + アンサンブル)で予測',
        'footer_warning': '⚠️ 本システムの予測結果は参考値です。',
        'mlp_pred_col': 'MLP予測',
        'ensemble_pred_col': 'アンサンブル平均',
        'pred_diff_col': '予測差'
    },
    'en': {
        'title': '👶 Pediatric SE_p Prediction System',
        'language': 'Language / 言語',
        'patient_info': '📋 Patient Information',
        'basic_info': 'Basic Information',
        'patient_id': 'Patient ID',
        'patient_id_placeholder': 'e.g., P12345',
        'age': 'Age (years)',
        'age_help': 'Enter pediatric patient age',
        'gender': 'Gender',
        'female': 'Female',
        'male': 'Male',
        'eye_side': 'Eye',
        'right_eye': 'Right Eye',
        'left_eye': 'Left Eye',
        'measurements': 'Ophthalmic Measurements',
        'k_avg': 'K(AVG) - Mean Corneal Curvature',
        'k_avg_help': 'Mean corneal curvature value',
        'al': 'AL - Axial Length (mm)',
        'al_help': 'Axial length measurement',
        'lt': 'LT - Lens Thickness (mm)',
        'lt_help': 'Lens thickness',
        'acd': 'ACD - Anterior Chamber Depth (mm)',
        'acd_help': 'Anterior chamber depth',
        'predict_button': '🔍 Predict',
        'prediction_results': '📊 Prediction Results',
        'mlp_title': '🤖 MLP Prediction (Best Model)',
        'ensemble_title': '📊 Ensemble Average (10 Models)',
        'performance_metrics': 'Performance Metrics:',
        'prediction_diff': '💡 **Prediction Difference:**',
        'strong_myopia': '⚠️ Strong Myopia Tendency',
        'mild_myopia': '📊 Mild Myopia Tendency',
        'good_range': '✅ Good Range',
        'hyperopia': '⚠️ Hyperopia Tendency',
        'all_models_detail': '📋 All Models Prediction Details',
        'model': 'Model',
        'prediction_value': 'Prediction (D)',
        'distribution_title': 'Prediction Distribution (All Models)',
        'input_summary': '📝 Input Data Summary',
        'item': 'Item',
        'value': 'Value',
        'save_result': '💾 Save Result',
        'save_success': '✅ Prediction result saved!',
        'input_instruction': '👈 Enter patient information in the sidebar and click "Predict" button.',
        'mlp_info': '🤖 MLP Model',
        'mlp_desc1': 'Best performing single model',
        'mlp_desc2': 'Neural Network',
        'ensemble_info': '📊 Ensemble Average',
        'ensemble_desc1': 'Average of 10 models',
        'ensemble_desc2': 'Stability focused',
        'batch_prediction': '📊 Batch Prediction (Multiple Patients)',
        'upload_excel': 'Upload Excel File',
        'data_loaded': '✅ {count} records loaded',
        'batch_predict_button': '🚀 Run Batch Prediction',
        'download_results': '📥 Download Results',
        'error': 'Error: {error}',
        'footer_title': 'Pediatric SE_p Prediction System v1.0',
        'footer_desc': '👶 Dual Model Prediction (MLP + Ensemble)',
        'footer_warning': '⚠️ Prediction results are for reference only.',
        'mlp_pred_col': 'MLP Prediction',
        'ensemble_pred_col': 'Ensemble Average',
        'pred_diff_col': 'Prediction Diff'
    }
}

# セッション状態の初期化
if 'language' not in st.session_state:
    st.session_state.language = 'ja'

def t(key):
    """翻訳テキストを取得"""
    return TRANSLATIONS[st.session_state.language].get(key, key)

# カスタムCSS
st.markdown("""
<style>
    .main-header {
        font-size: 36px;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 30px;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    .mlp-prediction {
        background-color: #e3f2fd;
        border-left: 5px solid #2196F3;
    }
    .ensemble-prediction {
        background-color: #e8f5e9;
        border-left: 5px solid #4CAF50;
    }
    .prediction-value {
        font-size: 32px;
        font-weight: bold;
        margin: 10px 0;
    }
    .language-selector {
        position: fixed;
        top: 10px;
        right: 10px;
        z-index: 999;
        background: white;
        padding: 10px;
        border-radius: 5px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# タイトルと言語切り替え
col_title, col_lang = st.columns([4, 1])

with col_title:
    st.markdown(f'<p class="main-header">{t("title")}</p>', unsafe_allow_html=True)

with col_lang:
    language_options = {'日本語': 'ja', 'English': 'en'}
    selected_lang = st.selectbox(
        t('language'),
        options=list(language_options.keys()),
        index=0 if st.session_state.language == 'ja' else 1,
        key='lang_select'
    )
    st.session_state.language = language_options[selected_lang]

st.markdown("---")

# モデル読み込み
@st.cache_resource
def load_all_models():
    try:
        with open('model_info.json', 'r', encoding='utf-8') as f:
            info = json.load(f)
        scaler = joblib.load('scaler.pkl')
        models = {}
        for model_name, file_name in info['saved_model_files'].items():
            model_path = f'model_{file_name}.pkl'
            if os.path.exists(model_path):
                models[model_name] = joblib.load(model_path)
        return models, scaler, info
    except Exception as e:
        st.error(f"Model loading error: {e}")
        return None, None, None

models, scaler, model_info = load_all_models()

if models is None:
    st.error("⚠️ Model files not found.")
    st.stop()

# サイドバー
st.sidebar.header(t('patient_info'))

with st.sidebar:
    st.markdown(f"### {t('basic_info')}")
    patient_id = st.text_input(t('patient_id'), placeholder=t('patient_id_placeholder'))
    age = st.number_input(t('age'), min_value=1, max_value=18, value=8, step=1, help=t('age_help'))
    
    gender_options = {t('female'): 0, t('male'): 1}
    gender_display = st.selectbox(t('gender'), options=list(gender_options.keys()))
    gender_num = gender_options[gender_display]
    
    eye_options = [t('right_eye'), t('left_eye')]
    eye_side = st.selectbox(t('eye_side'), options=eye_options)
    
    st.markdown("---")
    st.markdown(f"### {t('measurements')}")
    
    k_avg = st.number_input(t('k_avg'), min_value=6.0, max_value=9.0, 
                           value=7.72, step=0.01, format="%.2f", help=t('k_avg_help'))
    al = st.number_input(t('al'), min_value=20.0, max_value=32.0, 
                        value=24.22, step=0.01, format="%.2f", help=t('al_help'))
    lt = st.number_input(t('lt'), min_value=2.0, max_value=6.0, 
                        value=3.44, step=0.01, format="%.2f", help=t('lt_help'))
    acd = st.number_input(t('acd'), min_value=2.0, max_value=5.0, 
                         value=3.81, step=0.01, format="%.2f", help=t('acd_help'))
    
    st.markdown("---")
    predict_button = st.button(t('predict_button'), use_container_width=True, type="primary")

# メインエリア
if predict_button:
    input_data = np.array([[age, gender_num, k_avg, al, lt, acd]])
    input_data_scaled = scaler.transform(input_data)
    
    predictions = {}
    for model_name, model in models.items():
        if model_name in ['Linear Regression', 'Ridge', 'Lasso', 'MLP']:
            pred = model.predict(input_data_scaled)[0]
        else:
            pred = model.predict(input_data)[0]
        predictions[model_name] = pred
    
    mlp_prediction = predictions['MLP']
    ensemble_prediction = np.mean(list(predictions.values()))
    
    st.markdown(f"## {t('prediction_results')}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class="prediction-box mlp-prediction">
            <h3>{t('mlp_title')}</h3>
            <div class="prediction-value" style="color: #2196F3;">
                {mlp_prediction:.2f} D
            </div>
            <p><strong>{t('performance_metrics')}</strong></p>
            <ul>
                <li>R² = 0.9478</li>
                <li>RMSE = 0.7904</li>
                <li>MAE = 0.6010</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="prediction-box ensemble-prediction">
            <h3>{t('ensemble_title')}</h3>
            <div class="prediction-value" style="color: #4CAF50;">
                {ensemble_prediction:.2f} D
            </div>
            <p><strong>{t('performance_metrics')}</strong></p>
            <ul>
                <li>R² = 0.9326</li>
                <li>RMSE = 0.8980</li>
                <li>MAE = 0.6572</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    diff = abs(mlp_prediction - ensemble_prediction)
    st.info(f"{t('prediction_diff')} {diff:.2f} D")
    
    avg_prediction = (mlp_prediction + ensemble_prediction) / 2
    
    if avg_prediction < -3:
        interpretation = t('strong_myopia')
    elif avg_prediction < -1:
        interpretation = t('mild_myopia')
    elif avg_prediction < 1:
        interpretation = t('good_range')
    else:
        interpretation = t('hyperopia')
    
    st.markdown(f"### {interpretation}")
    
    with st.expander(t('all_models_detail')):
        pred_df = pd.DataFrame({
            t('model'): list(predictions.keys()),
            t('prediction_value'): [f"{v:.2f}" for v in predictions.values()]
        })
        st.dataframe(pred_df, use_container_width=True, hide_index=True)
        
        fig = go.Figure()
        fig.add_trace(go.Box(
            y=list(predictions.values()),
            name=t('prediction_value'),
            marker_color='lightblue'
        ))
        fig.add_hline(y=mlp_prediction, line_dash="dash", line_color="blue", 
                     annotation_text="MLP")
        fig.add_hline(y=ensemble_prediction, line_dash="dash", line_color="green", 
                     annotation_text="Ensemble")
        fig.update_layout(
            title=t('distribution_title'),
            yaxis_title="SE_p (D)",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown(f"### {t('input_summary')}")
    summary_data = {
        t('item'): [t('patient_id'), t('age'), t('gender'), t('eye_side'), 
                    'K(AVG)', 'AL', 'LT', 'ACD'],
        t('value'): [patient_id or "-", f"{age}", gender_display, eye_side,
                    f"{k_avg:.2f}", f"{al:.2f} mm", f"{lt:.2f} mm", f"{acd:.2f} mm"]
    }
    st.dataframe(pd.DataFrame(summary_data), hide_index=True, use_container_width=True)
    
    if st.button(t('save_result')):
        result_data = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'patient_id': patient_id,
            'age': age,
            'gender': gender_display,
            'eye_side': eye_side,
            'k_avg': k_avg,
            'al': al,
            'lt': lt,
            'acd': acd,
            'mlp_prediction': float(mlp_prediction),
            'ensemble_prediction': float(ensemble_prediction),
            'interpretation': interpretation
        }
        result_df = pd.DataFrame([result_data])
        result_df.to_csv('predictions_history.csv', mode='a', 
                       header=not os.path.exists('predictions_history.csv'),
                       index=False)
        st.success(t('save_success'))

else:
    st.info(t('input_instruction'))
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"### {t('mlp_info')}")
        st.write(f"- {t('mlp_desc1')}")
        st.write(f"- {t('mlp_desc2')}")
        st.write("- R² = 0.9478")
    
    with col2:
        st.markdown(f"### {t('ensemble_info')}")
        st.write(f"- {t('ensemble_desc1')}")
        st.write(f"- {t('ensemble_desc2')}")
        st.write("- R² = 0.9326")

# バッチ予測
st.markdown("---")
st.markdown(f"### {t('batch_prediction')}")

uploaded_file = st.file_uploader(t('upload_excel'), type=['xlsx', 'xls'])

if uploaded_file is not None:
    try:
        df_upload = pd.read_excel(uploaded_file)
        st.success(t('data_loaded').format(count=len(df_upload)))
        
        if st.button(t('batch_predict_button')):
            df_pred = df_upload.copy()
            
            # 性別の処理 (多言語対応)
            if df_pred['性別' if st.session_state.language == 'ja' else 'Gender'].dtype == 'object':
                gender_map_ja = {'女性': 0, '男性': 1}
                gender_map_en = {'Female': 0, 'Male': 1, 'female': 0, 'male': 0}
                
                col_name = '性別' if '性別' in df_pred.columns else 'Gender'
                if st.session_state.language == 'ja':
                    df_pred[col_name] = df_pred[col_name].map(gender_map_ja)
                else:
                    df_pred[col_name] = df_pred[col_name].map(gender_map_en)
            
            mlp_predictions = []
            ensemble_predictions = []
            
            age_col = '年齢' if '年齢' in df_pred.columns else 'Age'
            gender_col = '性別' if '性別' in df_pred.columns else 'Gender'
            
            for idx, row in df_pred.iterrows():
                input_data = np.array([[row[age_col], row[gender_col], row['K(AVG)'],
                                      row['AL'], row['LT'], row['ACD']]])
                input_data_scaled = scaler.transform(input_data)
                
                preds = []
                for model_name, model in models.items():
                    if model_name in ['Linear Regression', 'Ridge', 'Lasso', 'MLP']:
                        pred = model.predict(input_data_scaled)[0]
                    else:
                        pred = model.predict(input_data)[0]
                    preds.append(pred)
                    
                    if model_name == 'MLP':
                        mlp_pred = pred
                
                mlp_predictions.append(mlp_pred)
                ensemble_predictions.append(np.mean(preds))
            
            df_pred[t('mlp_pred_col')] = mlp_predictions
            df_pred[t('ensemble_pred_col')] = ensemble_predictions
            df_pred[t('pred_diff_col')] = abs(df_pred[t('mlp_pred_col')] - df_pred[t('ensemble_pred_col')])
            
            st.dataframe(df_pred, use_container_width=True)
            
            csv = df_pred.to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label=t('download_results'),
                data=csv,
                file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime='text/csv'
            )
    except Exception as e:
        st.error(t('error').format(error=str(e)))

# フッター
st.markdown("---")
st.markdown(f"""
<div style='text-align: center; color: gray; padding: 20px;'>
    <p><strong>{t('footer_title')}</strong></p>
    <p>{t('footer_desc')}</p>
    <p>{t('footer_warning')}</p>
</div>
""", unsafe_allow_html=True)
