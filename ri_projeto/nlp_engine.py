import math
from nltk.stem import RSLPStemmer # Stemmer para Português
import re

stemmer = RSLPStemmer()

def processar_texto(texto):
    # Limpeza e extração de radicais
    palavras = re.findall(r'\b\w+\b', texto.lower())
    return [stemmer.stem(p) for p in palavras]

def calcular_tf(radicais):
    tf_dict = {}
    for r in radicais:
        tf_dict[r] = tf_dict.get(r, 0) + 1
    total = len(radicais)
    return {r: count / total for r, count in tf_dict.items()}, tf_dict

def calcular_tfidf_e_cosseno(doc1_text, doc2_text):
    rads1 = processar_texto(doc1_text)
    rads2 = processar_texto(doc2_text)
    
    tf1_norm, tf1_abs = calcular_tf(rads1)
    tf2_norm, tf2_abs = calcular_tf(rads2)
    
    vocabulario = set(list(tf1_norm.keys()) + list(tf2_norm.keys()))
    
    # Cálculo IDF
    tfidf1, tfidf2 = {}, {}
    for termo in vocabulario:
        df = (1 if termo in tf1_norm else 0) + (1 if termo in tf2_norm else 0)
        idf = math.log10(2 / df)
        tfidf1[termo] = tf1_norm.get(termo, 0) * idf
        tfidf2[termo] = tf2_norm.get(termo, 0) * idf
        
    # Similaridade de Cosseno
    numerador = sum(tfidf1[t] * tfidf2[t] for t in vocabulario)
    norma1 = math.sqrt(sum(v**2 for v in tfidf1.values()))
    norma2 = math.sqrt(sum(v**2 for v in tfidf2.values()))
    
    sim = numerador / (norma1 * norma2) if (norma1 * norma2) > 0 else 0
    
    return {
        "rads1": rads1, "rads2": rads2,
        "tfidf1": tfidf1, "tfidf2": tfidf2,
        "similaridade": sim
    }