import streamlit as st
import numpy as np
import cv2
import pandas as pd
from backend import process_image
import time
from datetime import datetime

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="✨ DermaAI Pro - Advanced Skin Analysis",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items=None
)

# ============================================================================
# MINIMAL CSS - Only essential styling
# ============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&display=swap');
    
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }
    
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        font-family: 'Poppins', sans-serif;
    }
    
    [data-testid="stMain"] {
        background: transparent;
    }
    
    .block-container {
        max-width: 1400px;
    }
    
    h1 {
        color: #ffffff !important;
        text-align: center !important;
        font-size: 3em !important;
        margin-bottom: 10px !important;
    }
    
    h2 {
        color: #ffffff !important;
        margin-top: 20px !important;
    }
    
    h3 {
        color: #ffffff !important;
    }
    
    /* Remove code display */
    pre {
        display: none !important;
    }
    
    code {
        display: none !important;
    }
    
</style>
""", unsafe_allow_html=True)

# ============================================================================
# HEADER
# ============================================================================
st.markdown("# 🔬 DermaAI Pro - Skin Analysis")
st.markdown("<p style='text-align: center; color: #999; font-size: 0.95em;'>Advanced AI-Powered Skin Condition Analysis</p>", unsafe_allow_html=True)

# ============================================================================
# MAIN LAYOUT
# ============================================================================

# Image upload and display side by side
col_left, col_right = st.columns(2, gap="large")

with col_left:
    st.subheader("📸 Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

with col_right:
    st.subheader("🎯 Results")

# Process if file uploaded
if uploaded_file:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    uploaded_img = cv2.imdecode(file_bytes, 1)
    
    # Process image
    with st.spinner("🔍 Analyzing..."):
        start_time = time.time()
        annotated_img, results = process_image(uploaded_img)
        processing_time = time.time() - start_time
    
    # Display images side by side
    col_left, col_right = st.columns(2, gap="large")
    
    with col_left:
        st.write("**Original Image**")
        st.image(cv2.cvtColor(uploaded_img, cv2.COLOR_BGR2RGB), width="stretch")
        height, width = uploaded_img.shape[:2]
        st.info(f"📊 Size: {width}×{height} px | {uploaded_file.size / 1024:.1f} KB")
    
    with col_right:
        st.write("**Annotated Result**")
        st.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), width="stretch")
    
    # Results below
    st.markdown("---")
    st.subheader("📊 Analysis Results")
    
    if results and len(results) > 0:
        for idx, result in enumerate(results, 1):
            label = result['label']
            confidence = result['confidence']
            probabilities = result['probabilities']
            
            # Determine color
            if confidence >= 85:
                color = "green"
            elif confidence >= 70:
                color = "orange"
            else:
                color = "red"
            
            # Results columns
            res_col1, res_col2 = st.columns([0.6, 0.4])
            
            with res_col1:
                st.write(f"**Detection #{idx}: {label}**")
                st.progress(confidence / 100, text=f"Confidence: {confidence:.1f}%")
            
            with res_col2:
                st.metric("Confidence", f"{confidence:.1f}%")
            
            # Probabilities
            st.write("**Probability Distribution:**")
            prob_col1, prob_col2 = st.columns(2)
            
            prob_list = list(probabilities.items())
            for i, (class_name, prob) in enumerate(prob_list):
                if i % 2 == 0:
                    with prob_col1:
                        st.metric(class_name, f"{prob:.1f}%")
                else:
                    with prob_col2:
                        st.metric(class_name, f"{prob:.1f}%")
            
            st.markdown("---")
        
        # Statistics
        st.subheader("⚡ Performance Metrics")
        stat_col1, stat_col2, stat_col3 = st.columns(3)
        
        with stat_col1:
            st.metric("Processing Time", f"{processing_time:.2f}s")
        
        with stat_col2:
            st.metric("Faces Detected", len(results))
        
        with stat_col3:
            avg_conf = np.mean([r['confidence'] for r in results])
            st.metric("Avg Confidence", f"{avg_conf:.1f}%")
        
        # Export section
        st.markdown("---")
        st.subheader("💾 Export Results")
        
        exp_col1, exp_col2 = st.columns(2)
        
        with exp_col1:
            df = pd.DataFrame(results)
            df["probabilities"] = df["probabilities"].apply(str)
            df["box"] = df["box"].apply(str)
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            
            st.download_button(
                label="📊 Download CSV Report",
                data=csv_bytes,
                file_name=f"dermaai_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        with exp_col2:
            _, img_png = cv2.imencode(".png", annotated_img)
            img_bytes = img_png.tobytes()
            
            st.download_button(
                label="🖼️ Download Annotated Image",
                data=img_bytes,
                file_name=f"dermaai_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                mime="image/png"
            )
    
    else:
        st.warning("⚠️ No faces detected. Please upload a clear photo of a face.")

else:
    st.info("👈 Upload an image to begin analysis")