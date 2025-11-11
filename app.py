# Se necesita instalar estas librerías:
# pip install flask transformers torch scipy
from flask import Flask, request, send_file, jsonify
from transformers import VitsModel, AutoTokenizer
import torch
import scipy.io.wavfile
import io
import re # Para las pausas de puntuación

app = Flask(__name__)

# --- (NUEVO) Cargar TODOS los Modelos de IA ---
print("Cargando modelos de IA... Esto puede tardar la primera vez.")

# Creamos un diccionario para guardar nuestros modelos y tokenizers
MODELS = {}

try:
    # Modelo Quechua (quz)
    MODELS['quz'] = {
        'model': VitsModel.from_pretrained("facebook/mms-tts-quz"),
        'tokenizer': AutoTokenizer.from_pretrained("facebook/mms-tts-quz")
    }
    print("Modelo Quechua (quz) cargado.")
    
    # Modelo Español (spa)
    MODELS['spa'] = {
        'model': VitsModel.from_pretrained("facebook/mms-tts-spa"),
        'tokenizer': AutoTokenizer.from_pretrained("facebook/mms-tts-spa")
    }
    print("Modelo Español (spa) cargado.")
    
    # Modelo Inglés (eng)
    MODELS['eng'] = {
        'model': VitsModel.from_pretrained("facebook/mms-tts-eng"),
        'tokenizer': AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
    }
    print("Modelo Inglés (eng) cargado.")
    
    print("--- Todos los modelos cargados exitosamente. ---")

except Exception as e:
    print(f"Error fatal al cargar un modelo: {e}")
    print("Asegúrate de tener conexión a internet para descargar los modelos.")

# Definimos la duración de las pausas en segundos
COMMA_PAUSE_SEC = 0.25
PERIOD_PAUSE_SEC = 0.5

@app.route('/')
def index():
    # Servir la página principal (nuestro archivo HTML)
    return send_file('index.html')

@app.route('/generar-audio', methods=['POST'])
def generar_audio():
    try:
        data = request.json
        texto = data.get('texto')
        idioma = data.get('idioma') # 'quz', 'spa', 'eng'

        if not texto:
            return jsonify({"error": "No se proporcionó texto"}), 400
        
        # (NUEVO) Seleccionar el modelo y tokenizer correctos
        if idioma not in MODELS:
            return jsonify({"error": "Idioma no soportado o no cargado"}), 400
            
        modelo = MODELS[idioma]['model']
        tokenizer = MODELS[idioma]['tokenizer']
        
        print(f"Generando audio en [{idioma}] para: '{texto}'")

        # --- Preparación de Pausas y Silencios (Lógica de puntuación) ---
        sampling_rate = modelo.config.sampling_rate
        
        comma_silence = torch.zeros(int(COMMA_PAUSE_SEC * sampling_rate))
        period_silence = torch.zeros(int(PERIOD_PAUSE_SEC * sampling_rate))

        # --- Lógica de Procesamiento por Fragmentos ---
        chunks = re.split(r'([,.])', texto)
        final_waveforms = []

        with torch.no_grad():
            for chunk in chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                
                if chunk == ',':
                    final_waveforms.append(comma_silence)
                elif chunk == '.':
                    final_waveforms.append(period_silence)
                else:
                    inputs = tokenizer(chunk, return_tensors="pt")
                    output = modelo(**inputs).waveform
                    final_waveforms.append(output.squeeze())
        
        if not final_waveforms:
            return jsonify({"error": "No se pudo generar audio"}), 400

        # Concatenar todos los audios y silencios
        full_audio = torch.cat(final_waveforms)
        
        # --- Conversión de Audio ---
        audio_int16 = (full_audio.numpy() * 32767).astype('int16')
        
        buffer = io.BytesIO()
        scipy.io.wavfile.write(buffer, rate=sampling_rate, data=audio_int16)
        buffer.seek(0)

        print("Audio generado. Enviando archivo...")

        # (MODIFICADO) Ya no forzamos la descarga (as_attachment=True)
        # El frontend decidirá qué hacer con el archivo.
        return send_file(
            buffer,
            mimetype='audio/wav',
            download_name='audio_generado.wav'
        )

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)