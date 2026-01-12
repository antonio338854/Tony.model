import streamlit as st
import requests
import io
from PIL import Image
import time

# Configuração da Página
st.set_page_config(
    page_title="Tony Diffusion Pro",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilização Customizada (Design Moderno Dark)
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #ff3333;
        transform: scale(1.02);
    }
    .stTextInput>div>div>input {
        border-radius: 10px;
    }
    .img-container {
        border-radius: 20px;
        overflow: hidden;
        box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    }
    </style>
    """, unsafe_allow_html=True)

# Lógica de Integração com Hugging Face
# Utilizando um modelo potente e com menos restrições via API
API_URL = "https://api-inference.huggingface.co/models/SG161222/RealVisXL_V4.0"
# Nota: O usuário deve colocar o Token no Secrets do Streamlit ou input manual
headers = {}

def query_image(payload, api_token):
    headers["Authorization"] = f"Bearer {api_token}"
    response = requests.post(API_URL, headers=headers, json=payload)
    if response.status_code == 200:
        return response.content
    elif response.status_code == 503: # Modelo carregando
        st.warning("O modelo está acordando nos servidores... Aguarde 20 segundos.")
        time.sleep(20)
        return query_image(payload, api_token)
    else:
        st.error(f"Erro na API: {response.status_code}")
        return None

# Interface Lateral
with st.sidebar:
    st.title("⚙️ Configurações")
    hf_token = st.text_input("Hugging Face Token", type="password", help="Pegue seu token em huggingface.co/settings/tokens")
    
    st.divider()
    st.subheader("Parâmetros")
    negative_prompt = st.text_area("Negative Prompt", value="low quality, blurry, distorted, low resolution")
    steps = st.slider("Qualidade (Steps)", 20, 50, 30)
    guidance_scale = st.slider("Fidelidade ao Prompt", 1.0, 20.0, 7.5)

# Interface Principal
st.title("🎨 Tony Diffusion Unfiltered")
st.markdown("---")

col1, col2 = st.columns([1, 1])

with col1:
    prompt = st.text_area(
        "Descreva a imagem que deseja criar:",
        placeholder="Ex: A futuristic cyberpunk city, 8k, highly detailed, realistic texture...",
        height=150
    )
    
    generate_btn = st.button("🚀 Gerar Imagem")

with col2:
    if generate_btn:
        if not hf_token:
            st.error("Por favor, insira seu Token do Hugging Face na barra lateral.")
        elif not prompt:
            st.warning("O campo de prompt não pode estar vazio.")
        else:
            with st.spinner("🧠 Processando sua visão..."):
                payload = {
                    "inputs": prompt,
                    "parameters": {
                        "negative_prompt": negative_prompt,
                        "num_inference_steps": steps,
                        "guidance_scale": guidance_scale
                    },
                    "options": {"wait_for_model": True}
                }
                
                image_bytes = query_image(payload, hf_token)
                
                if image_bytes:
                    image = Image.open(io.BytesIO(image_bytes))
                    st.image(image, use_column_width=True, caption="Imagem Gerada com Sucesso!")
                    
                    # Botão de Download
                    buf = io.BytesIO()
                    image.save(buf, format="PNG")
                    byte_im = buf.getvalue()
                    st.download_button(
                        label="💾 Baixar Imagem",
                        data=byte_im,
                        file_name="tony_diffusion_gen.png",
                        mime="image/png"
                    )
                else:
                    st.error("Falha ao gerar imagem. Verifique seu Token ou tente novamente.")

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center;'>Desenvolvido por Tony - IA Senior Engineer</p>", unsafe_allow_html=True)
