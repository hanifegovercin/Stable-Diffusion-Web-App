import os
import io
import base64
import sys
from flask import Flask, render_template, request, jsonify
from PIL import Image
import torch
from torch import autocast
from diffusers import StableDiffusionPipeline

# Kullanım dışı bırakılmış uyarıları gizlemek için
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

auth_token = "" 

# Flask uygulamasını başlatma
app = Flask(__name__)

# Model yükleme işlemini sadece bir kere yap
pipe = None
MODEL_ID = "CompVis/stable-diffusion-v1-4"


@app.before_request
def load_model():
    """
    Uygulama başlamadan önce modeli yükler.
    Modelin sadece bir kere yüklendiğinden emin olmak için 'global pipe' kontrolü yapılır.
    """
    global pipe
    if pipe is None:
        print("Model yükleniyor, lütfen bekleyin...")
        
        device = "mps" 

        try:
            # Model yüklenirken torch_dtype=torch.float16 ve revision="fp16" parametreleri,
            # Apple Silicon üzerinde daha hızlı ve daha az bellek kullanımı sağlar.
            pipe = StableDiffusionPipeline.from_pretrained(
                MODEL_ID, 
                revision="fp16", 
                torch_dtype=torch.float16, 
                use_auth_token=auth_token if auth_token else None
            )
            pipe.to(device)
            print("Model başarıyla yüklendi. Uygulama hazır.")
        except Exception as e:
            print(f"Model yüklenirken hata oluştu: {e}", file=sys.stderr)
            # Eğer yüklemede hata olursa, pipe'ı None olarak bırakırız ve uygulama 500 hatası döndürür.
    
@app.route('/') 
def index():
    """Ana sayfayı (index.html) gösterir. Bu, 404 hatasını çözecektir."""
    return render_template('index.html')

@app.route('/generate-image', methods=['POST'])
def generate_image():
    """Kullanıcının metninden görüntü oluşturur."""
    global pipe
    if pipe is None:
        return jsonify({"error": "Model henüz yüklenmedi veya yüklenirken hata oluştu. Lütfen sunucu konsolunu kontrol edin."}), 500

    data = request.get_json()
    prompt_text = data.get('prompt')

    if not prompt_text:
        return jsonify({"error": "Lütfen bir metin (prompt) girin."}), 400

    try:
        # Görüntü oluşturma işlemi
        # 'mps' hızlandırma bağlamında çalıştırılır.
        with autocast("mps"):
            # guidance_scale: Görüntü kalitesini ve metne uygunluğunu kontrol eder (tipik değerler 7.5-10).
            result = pipe(prompt_text, guidance_scale=8.5)
            # İlk oluşturulan görüntüyü alır
            image: Image.Image = result.images[0] 

        # Görüntüyü bellekte Base64 formatına dönüştürme (web'de göstermek için)
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        img_data = f"data:image/png;base64,{img_str}"

        return jsonify({"image_data": img_data})

    except Exception as e:
        print(f"Görüntü oluşturulurken hata: {e}", file=sys.stderr)
        return jsonify({"error": f"Görüntü oluşturulurken bir hata oluştu: {str(e)}"}), 500

# Uygulamayı başlatma
if __name__ == '__main__':
    # Flask sunucusu, her IP adresinden erişime izin verir (0.0.0.0)
    # Geliştirme modunda başlatıyoruz.
    app.run(host='0.0.0.0', port=5001)
