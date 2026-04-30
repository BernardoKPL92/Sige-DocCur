from flask import Flask, render_template, request
import os
import pdfplumber
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords

# Configuração NLTK
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'

def limpar_texto(texto):
    if not texto: return ""
    texto = texto.lower()
    texto = re.sub(r'\d+', '', texto)
    texto = re.sub(r'[^\w\s]', '', texto)
    
    try:
        stop_words = set(stopwords.words('portuguese'))
    except:
        stop_words = set()
        
    ruidos = ['angola', 'ministério', 'educação', 'programa', 'classe']
    palavras = [w for w in texto.split() if w not in stop_words and w not in ruidos]
    return " ".join(palavras)

def extrair_pdf(caminho):
    texto = ""
    try:
        with pdfplumber.open(caminho) as pdf:
            for p in pdf.pages:
                extraido = p.extract_text()
                if extraido:
                    texto += extraido
    except Exception as e:
        print(f"Erro ao ler PDF: {e}")
    return texto

@app.route('/', methods=['GET', 'POST'])
def index():
    # Inicialização das variáveis para evitar UndefinedError no GET
    sim = None
    matriz = []
    relatorio = None

    if request.method == 'POST':
        f1 = request.files.get('file1')
        f2 = request.files.get('file2')
        
        if f1 and f2:
            # Salvamento
            path1 = os.path.join(app.config['UPLOAD_FOLDER'], f1.filename)
            path2 = os.path.join(app.config['UPLOAD_FOLDER'], f2.filename)
            f1.save(path1)
            f2.save(path2)

            # 1. Processamento de Texto
            t1_limpo = limpar_texto(extrair_pdf(path1))
            t2_limpo = limpar_texto(extrair_pdf(path2))
            
            palavras1 = t1_limpo.split()
            palavras2 = t2_limpo.split()

            if t1_limpo and t2_limpo:
                # 2. Vetorização e Similaridade
                vec = TfidfVectorizer()
                matrix = vec.fit_transform([t1_limpo, t2_limpo])
                sim_val = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
                sim = float(sim_val)

                # 3. Construção da Matriz de Termos
                feature_names = vec.get_feature_names_out()
                for i, palavra in enumerate(feature_names):
                    tfidf_val = matrix[1, i] # Peso no Documento 2
                    if tfidf_val > 0:
                        matriz.append({
                            'radical': palavra,
                            'tf1': palavras1.count(palavra),
                            'tf2': palavras2.count(palavra),
                            'tfidf2': float(tfidf_val)
                        })
                
                matriz = sorted(matriz, key=lambda x: x['tfidf2'], reverse=True)[:50]

                # 4. Lógica do Relatório (Definição de set1 e set2 antes do uso)
                set1 = set(palavras1)
                set2 = set(palavras2)
                comuns = list(set1.intersection(set2))[:12]

                if sim >= 1.0:
                    status_texto = "Os documentos são <b>idênticos</b> ou possuem o exato mesmo conteúdo semântico."
                    titulo_rel = "Alerta: Redundância Total"
                else:
                    status_texto = "Os documentos possuem <b>divergências positivas</b>. Existe uma progressão clara entre os conteúdos analisados."
                    titulo_rel = "Análise de Progressão Curricular"

                relatorio = {
                    "titulo": titulo_rel,
                    "texto": status_texto,
                    "comuns_formatados": ", ".join(comuns) if comuns else "Nenhum radical comum identificado"
                }

    return render_template('index.html', sim=sim, matriz=matriz, relatorio=relatorio)

if __name__ == '__main__':
    if not os.path.exists('uploads'): os.makedirs('uploads')
    app.run(debug=True, port=5000)