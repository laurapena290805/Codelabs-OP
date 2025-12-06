# Requisitos (si falta): pip install scikit-learn pandas numpy joblib

import re, random, numpy as np, pandas as pd  # re=expresiones regulares, random=aleatoriedad, numpy/pandas=manipulación de datos
from sklearn.model_selection import train_test_split, cross_val_score  # utilidades para dividir datos y validar
from sklearn.pipeline import make_pipeline  # encadena pasos de preprocesamiento + modelo en un solo objeto
from sklearn.feature_extraction.text import TfidfVectorizer  # convierte texto en vectores numéricos (TF-IDF)
from sklearn.svm import LinearSVC  # clasificador SVM lineal (rápido y efectivo para texto)
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score  # métricas para evaluar el modelo
import joblib  # guardar y cargar modelos entrenados (a disco)

random.seed(42); np.random.seed(42)  # fijamos semillas para que los resultados sean reproducibles

# 1) Dataset sintético realista (puedes reemplazar por tu CSV real)
ventas = [
    "Quiero saber el precio del plan premium",
    "¿Tienen descuentos por volumen para empresas?",
    "¿Cómo puedo pagar? ¿Tarjeta o transferencia?",
    "Estoy interesado en comprar 10 unidades",
    "¿Cuánto cuesta el plan anual y cómo se factura?"
]
soporte = [
    "No puedo iniciar sesión, sale error 403",
    "La app se cierra al abrir el carrito",
    "La impresora no conecta por wifi, ya reinicié",
    "Se perdió mi pedido en la app, ayuda",
    "No me llega el código de verificación"
]
queja = [
    "El pedido llegó incompleto y nadie responde",
    "Muy mala atención, llegó tarde y mal empacado",
    "Estoy inconforme, el producto vino dañado",
    "Demasiada demora, pésimo servicio",
    "Me trataron mal por WhatsApp, muy groseros"
]

# --- Nuevas clases base ---
dudas = [
    "¿Cuál es el horario de atención?",
    "¿Dónde están ubicados?",
    "¿Cómo recupero mi contraseña?",
    "¿El envío es gratuito?",
    "¿Puedo cambiar mi plan después?"
]

felicitaciones = [
    "Excelente atención, muchas gracias",
    "Muy contento con el servicio, sigan así",
    "Todo perfecto, me encantó la experiencia",
    "Rápido y efectivo, felicitaciones",
    "Muy amables, estoy satisfecho"
]

otros = [
    "Revisando su página encontré un error en los términos",
    "Quisiera compartir una sugerencia para la app",
    "Estoy participando en la encuesta de satisfacción",
    "Prueba de sistema, ignorar mensaje",
    "Solo escribo para confirmar recepción"
]

def variar(s):
    extras = ["", "!", "!!", " por favor", " urgente", " de verdad", " gracias"]
    return s + random.choice(extras)

data = []
for _ in range(20):  # repetimos para generar más datos con pequeñas variaciones
    data += [(variar(x), "ventas") for x in ventas]
    data += [(variar(x), "soporte") for x in soporte]
    data += [(variar(x), "queja")   for x in queja]
    data += [(variar(x), "dudas") for x in dudas]
    data += [(variar(x), "felicitaciones") for x in felicitaciones]
    data += [(variar(x), "otros") for x in otros]

df = pd.DataFrame(data, columns=["texto","etiqueta"]).sample(frac=1, random_state=42).reset_index(drop=True)
print("Muestras:", len(df), df["etiqueta"].value_counts().to_dict())

# 2) Limpieza simple
def limpiar(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-záéíóúñü0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

df["texto_clean"] = df["texto"].apply(limpiar)

# 3) Split estratificado
X_train, X_test, y_train, y_test = train_test_split(
    df["texto_clean"], df["etiqueta"], test_size=0.2, random_state=42, stratify=df["etiqueta"]
)

# 4) Pipeline TF-IDF + SVM
pipe = make_pipeline(
    TfidfVectorizer(max_features=30000, ngram_range=(1,2), min_df=2),
    LinearSVC(class_weight="balanced", random_state=42)
)

# 5) Entrenamiento y evaluación
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)

acc = accuracy_score(y_test, pred)
print(f"\nAccuracy test: {acc:.3f}\n")
print("Reporte por clase:\n", classification_report(y_test, pred, digits=3))
cm = confusion_matrix(y_test, pred, labels=["ventas","soporte","queja","dudas","felicitaciones","otros"])
print("\nMatriz de confusión (filas=real, cols=pred):\n", pd.DataFrame(cm,
      index=["real_ventas","real_soporte","real_queja","real_dudas","real_felicitaciones","real_otros"],
      columns=["pred_ventas","pred_soporte","pred_queja","pred_dudas","pred_felicitaciones","pred_otros"]))

# 6) Validación cruzada
scores = cross_val_score(pipe, df["texto_clean"], df["etiqueta"], cv=5, scoring="f1_macro")
print(f"\nCV 5-fold F1_macro: media={scores.mean():.3f} ±{scores.std():.3f}")

# 7) Enrutador de mensajes actualizado
def enrutar_mensajes(textos):
    tx = [limpiar(t) for t in textos]
    etiquetas = pipe.predict(tx)
    area = {
        "ventas":"Equipo Ventas",
        "soporte":"Mesa Soporte",
        "queja":"Atención al Cliente",
        "dudas":"Centro de Información",
        "felicitaciones":"Relaciones Públicas",
        "otros":"Administración"
    }
    rutas = [area[e] for e in etiquetas]
    return list(zip(textos, etiquetas, rutas))

# 8) Pruebas nuevas
nuevos = [
    "No me funciona el inicio de sesión, ayuda urgente",
    "¿Cuál es la dirección de la oficina principal?",
    "Muy buena atención, todo excelente",
    "Estoy muy inconforme, demoraron demasiado",
    "Me interesa comprar 20 licencias con descuento",
    "Tengo una sugerencia para mejorar la aplicación",
    "¿El envío está incluido en el precio?",
    "Gracias por la rapidez, me sorprendieron gratamente",
    "Quiero pagar pero no sé si aceptan Nequi",
    "Prueba técnica, favor ignorar este mensaje"
]

print("\nEnrutamiento de mensajes nuevos:")
for texto, etiqueta, ruta in enrutar_mensajes(nuevos):
    print(f"- '{texto}' -> clase: {etiqueta} | ruta: {ruta}")

# 9) Guardar y cargar (producción)
joblib.dump(pipe, "pipeline_triage.joblib")
print("\nPipeline guardado en pipeline_triage.joblib")

loaded = joblib.load("pipeline_triage.joblib")
print("Test carga:", loaded.predict(["No puedo entrar a mi cuenta, sale error 500"])[0])


# 9) (Opcional) Clasificación en lote desde CSV real
#    Si tienes un archivo real con mensajes, puedes clasificar en lote y exportar resultados.
# df_real = pd.read_csv("mensajes.csv")  # columnas: id, texto
# df_real["texto_clean"] = df_real["texto"].apply(limpiar)
# df_real["etiqueta"] = loaded.predict(df_real["texto_clean"])
# df_real["ruta"] = df_real["etiqueta"].map({"ventas":"Equipo Ventas","soporte":"Mesa Soporte","queja":"Atención al Cliente"})
# df_real.to_csv("mensajes_enrutados.csv", index=False)
# print("Archivo 'mensajes_enrutados.csv' generado con la ruta de cada mensaje.")