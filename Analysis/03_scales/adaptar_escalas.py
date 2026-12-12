#%%
import pandas as pd
#%%
# Ruta al archivo Excel
archivo_excel = r"C:\Users\lucil\OneDrive\Escritorio\analisis_escalas\Antesala Experimental Encuestas Preliminares_numeros.xlsx"  # Ruta corregida

# Cargar el archivo de Excel, ajustar el header 

df = pd.read_csv('AnalisisDobleEncabezado.csv', header=1)

# Seleccionar las columnas correspondientes a las respuestas de los ítems (GH3:GL40). Contienen las respuestas para los ítems del MWQ
# También, las filas deben ser 2 en adelante (de la fila 3 a la 40).

index_MWQ_1 = df.columns.get_loc('Me resulta difícil mantener la concentración en trabajos sencillos o repetitivos')
index_MWQ_2 = df.columns.get_loc('Me distraigo durante conferencias y presentaciones.')
items = df.iloc[:, index_MWQ_1:index_MWQ_2+1]  # De fila 3 a 40, y de columna GH a GL
# Calcular el puntaje final para cada participante (promedio de las respuestas)
# Sumar las respuestas y dividir por el número de ítems
df['MWQ'] = items.sum(axis=1) / (index_MWQ_2 - index_MWQ_1 + 1)  
# Mostrar el puntaje de cada participante
 #%%
index_BDI_1 = df.columns.get_loc('Tristeza')
index_BDI_2 = df.columns.get_loc('Pérdida de Interés en el Sexo')
items = df.iloc[:, index_BDI_1:index_BDI_2+1]  # De fila 3 a 40, y de columna GH a GL
# Calcular el puntaje final para cada participante (promedio de las respuestas)
# Sumar las respuestas y dividir por el número de ítems
df['BDI'] = items.sum(axis=1) / (index_BDI_2 - index_BDI_1 + 1)  # Sumar las respuestas y dividir por la cantidad de ítems
# Mostrar el puntaje de cada participante
print(df[['respondent_id', 'BDI']])
#%%
index_TAS_1 = df.columns.get_loc('A veces me siento y vivo las cosas como cuando era niño.')
index_TAS_2 = df.columns.get_loc('Una puesta de sol puede conmoverme enormemente.')
tas_items = df.iloc[:, index_TAS_1:index_TAS_2+1]
tas_items_num = (tas_items == 1).astype(int)
df["TAS"] = tas_items_num.sum(axis=1)
print(df[["respondent_id", "TAS"]])

#%%
#SRIS-SR/SRIS-IN
# Función para invertir ítems en escala 1 a 6
def invertir(val):
    try:
        return 7 - int(val)
    except:
        return pd.NA
# Ítems de Self-Reflection (12)
items_SR = [
    "No pienso habitualmente en mis pensamientos.",  # R
    "No estoy realmente interesado en analizar mi comportamiento.",  # R
    "Es importante para mí evaluar las cosas que hago.",
    "Estoy muy interesado en examinar lo que pienso.",
    "Rara vez dedico tiempo a la autorreflexión.",  # R
    "A menudo pienso en lo que siento.",
    "Por lo general tengo una idea muy clara de por qué me he comportado de cierta manera.",
    "Es importante para mí tratar de entender lo que significan mis sentimientos.",
    "Realmente no pienso en por qué me comporto de la forma en que lo hago.",  # R
    "Tengo una clara necesidad de comprender la forma en que funciona mi mente.",
    "Con frecuencia me tomo un tiempo para reflexionar sobre mis pensamientos.",
    "Es importante para mí poder entender cómo surgen mis pensamientos."
]

items_SR_inv = [
    "No pienso habitualmente en mis pensamientos.",
    "No estoy realmente interesado en analizar mi comportamiento.",
    "Rara vez dedico tiempo a la autorreflexión.",
    "Realmente no pienso en por qué me comporto de la forma en que lo hago."
]

# Ítems de Insight (8)
items_IN = [
    "Normalmente soy consciente de mis pensamientos.",
    "A menudo me confunde la forma en que me siento acerca de las cosas.",  # R
    "A menudo soy consciente de que tengo un sentimiento, pero a menudo no sé muy bien cuál es.",  # R
    "Examino mis sentimientos con frecuencia.",
    "Mi comportamiento a menudo me desconcierta.",  # R
    "Pensar en mis pensamientos me confunde más.",  # R
    "A menudo me resulta difícil dar sentido a lo que siento.",  # R
    "Suelo saber por qué me siento de determinada manera."
]

items_IN_inv = [
    "A menudo me confunde la forma en que me siento acerca de las cosas.",
    "A menudo soy consciente de que tengo un sentimiento, pero a menudo no sé muy bien cuál es.",
    "Mi comportamiento a menudo me desconcierta.",
    "Pensar en mis pensamientos me confunde más.",
    "A menudo me resulta difícil dar sentido a lo que siento."
]
# Extraer los ítems del DataFrame
df_SR = df[items_SR].copy()
df_IN = df[items_IN].copy()

# Invertir solo los que corresponden
for item in items_SR_inv:
    df_SR[item] = df_SR[item].apply(invertir)


for item in items_IN_inv:
    df_IN[item] = df_IN[item].apply(invertir)

# Asegurarnos de que todos los valores sean numéricos
df_SR = df_SR.apply(pd.to_numeric, errors="coerce")
df_IN = df_IN.apply(pd.to_numeric, errors="coerce")

# Calcular promedios
df["SRIS_Reflection"] = df_SR.mean(axis=1)
df["SRIS_Insight"] = df_IN.mean(axis=1)

# Mostrar los resultados
print(df[["respondent_id", "SRIS_Reflection", "SRIS_Insight"]])

#%%
# Big Five Inventory
# Función para invertir ítems en escala de 1 a 5
def invertir_bfi(val):
    try:
        return 6 - int(val)
    except:
        return pd.NA
# Extraversión
items_ext = [
    "A quien le gusta hablar",
    "Que es reservado/a",  # R
    "Que está lleno/a de energía",
    "Que siempre genera mucho entusiasmo",
    "Que tiende a ser callado/a",  # R
    "Que tiene una personalidad asertiva",
    "Que a veces es tímido/a e inhibido/a",  # R
    "Que es sociable"
]
items_inv_ext = [
    "Que es reservado/a", 
    "Que tiende a ser callado/a", 
    "Que a veces es tímido/a e inhibido/a"
]

# Amabilidad
items_agr = [
    "Que tiende siempre a encontrar fallas en los demás",  # R
    "Que ayuda a los demás y no es egoísta",
    "Que empieza peleas con los demás",  # R
    "Que tiene una naturaleza por lo cual puede perdonar",
    "Que generalmente es muy confiable",
    "Que puede ser frío/a y distante",  # R
    "Que es muy considerado/a y amable con los demás",
    "Que a veces puede tratar mal a los demás",  # R
    "A quien le gusta cooperar con los demás"
]
items_inv_agr = [
    "Que tiende siempre a encontrar fallas en los demás",
    "Que empieza peleas con los demás",
    "Que puede ser frío/a y distante",
    "Que a veces puede tratar mal a los demás"
]

# Responsabilidad
items_con = [
    "Que tiene capacidad para finalizar una tarea",
    "Que puede ser un poco descuidado/a",  # R
    "Que es un trabajador/a confiable",
    "Que tiende a ser desorganizado/a",  # R
    "Que tiende a ser perezoso/a",  # R
    "Que persevera hasta que las tareas estén terminadas",
    "Que hace las cosas de modo eficiente",
    "Que puede fijarse metas y seguirlas",
    "Que se distrae fácilmente"  # R
]
items_inv_con = [
    "Que puede ser un poco descuidado/a",
    "Que tiende a ser desorganizado/a",
    "Que tiende a ser perezoso/a",
    "Que se distrae fácilmente"
]

# Neuroticismo
items_neu = [
    "Que es depresivo/a o triste",
    "Que es relajado/a y que maneja bien los problemas",  # R
    "Que puede ser tenso/a",
    "Que se preocupa mucho por todo",
    "Que es emocionalmente estable y que no se altera fácilmente",  # R
    "Que puede tener alteraciones en los estados de ánimo",
    "Que permanece calmo/a en situaciones tensas",  # R
    "Que se pone nervioso/a fácilmente"
]
items_inv_neu = [
    "Que es relajado/a y que maneja bien los problemas",
    "Que es emocionalmente estable y que no se altera fácilmente",
    "Que permanece calmo/a en situaciones tensas"
]

# Apertura a la experiencia
items_ope = [
    "Que es original y a quien se le ocurren nuevas ideas",
    "Que es curioso/a respecto de las cosas",
    "Que es ingenioso/a",
    "Que tiene una imaginación muy activa",
    "Que es imaginativo/a",
    "Que tiene valores artísticos",
    "Que prefiere el trabajo rutinario",  # R
    "A quien le gusta pensar y reflexionar",
    "Que tiene gustos sofisticados en arte, música o literatura",
    "Que tiene pocos intereses artísticos" # R
]
items_inv_ope = [
    "Que prefiere el trabajo rutinario",
    "Que tiene pocos intereses artísticos"
]
# Procesamiento general para cada subescala

def puntuar_subescala(df, items, items_invertidos, nombre):
    df_sub = df[items].copy()
    for item in items_invertidos:
        df_sub[item] = df_sub[item].apply(invertir_bfi)
    df_sub = df_sub.apply(pd.to_numeric, errors="coerce")
    df[nombre] = df_sub.mean(axis=1)

# Calcular cada subescala
puntuar_subescala(df, items_ext, items_inv_ext, "BFI_Extraversión")
puntuar_subescala(df, items_agr, items_inv_agr, "BFI_Amabilidad")
puntuar_subescala(df, items_con, items_inv_con, "BFI_Responsabilidad")
puntuar_subescala(df, items_neu, items_inv_neu, "BFI_Neuroticismo")
puntuar_subescala(df, items_ope, items_inv_ope, "BFI_Apertura")

# Ver resultados
print(df[["respondent_id", "BFI_Extraversión", "BFI_Amabilidad", "BFI_Responsabilidad", "BFI_Neuroticismo", "BFI_Apertura"]])

#%%
# ADHD-RS – Escala de Déficit de Atención / Hiperactividad en Adultos
# Ítems de Inatención (9 ítems)
items_inatencion = [
    "Al hacer mi trabajo no logro fijar mi atención en los detalles o cometo errores por no tener cuidado",
    "Tengo dificultad para sostener mi atención en las tareas o en las actividades de diversión",
    "No presto atención cuando se me habla directamente",
    "No sigo instrucciones de principio a fin y no termino el trabajo asignado",
    "Tengo dificultad para organizar las tareas y actividades",
    "Me disgusta, evito o estoy reticente a llevar a cabo trabajo que requiera esfuerzo mental sostenido",
    "Pierdo cosas que son necesarias para llevar a cabo tareas o actividades",
    "Me distraigo fácilmente",
    "Soy olvidadizo en las actividades diarias"
]

# Ítems de Hiperactividad/Impulsividad (9 ítems)
items_hiperactividad = [
    "Meneo las manos o los pies o me muevo constantemente en mi asiento",
    "Me levanto del asiento en situaciones en donde se espera que permanezca sentado",
    "Me siento inquieto",
    "Tengo dificultades para llevar a cabo actividades en mi tiempo libre de manera calmada o para hacer cosas divertidas tranquilamente",
    "Me siento como si tuviese que «moverme continuamente» o «como si me empujara un motor»",
    "Hablo en exceso",
    "Contesto abruptamente antes de que otros terminen de hacerme la pregunta",
    "Tengo dificultad para esperar mi turno",
    "Interrumpo a los demás o soy entrometido"
]

# Asegurarse de que todas las respuestas estén como números
df_inatencion = df[items_inatencion].apply(pd.to_numeric, errors="coerce")
df_hiperactividad = df[items_hiperactividad].apply(pd.to_numeric, errors="coerce")

# Calcular puntajes
df["ADHD_Inatencion"] = df_inatencion.sum(axis=1)
df["ADHD_Hiperactividad"] = df_hiperactividad.sum(axis=1)
df["ADHD_Total"] = df["ADHD_Inatencion"] + df["ADHD_Hiperactividad"]

# Ver resultados
print(df[["respondent_id", "ADHD_Total", "ADHD_Inatencion", "ADHD_Hiperactividad"]])

#%%
# STAI-R (State Trait Anxiety Inventory - Rasgo)
# Lista completa de los ítems en encuesta
items_stair = [
    "Me siento bien",
    "Me siento nervioso",
    "Me siento “a gusto” conmigo mismo",
    "Quisiera ser tan feliz como otros parecen serlo",
    "Siento que fallo",
    "Me siento descansado",
    "Soy una persona tranquila, serena y calmada",
    "Siento que las dificultades se amontonan y no las puedo superar",
    "Me preocupo demasiado por cosas sin importancia",
    "Soy feliz",
    "Tengo malos pensamientos",
    "Me falta confianza en mí mismo",
    "Me siento seguro",
    "Puedo decidirme rápidamente",
    "Me siento \"fuera de lugar\"",
    "Me siento satisfecho",
    "Algunas cosas poco importantes ocupan mi cabeza y me molestan",
    "Los desengaños me afectan tanto que no me los puedo sacar de la cabeza",
    "Soy una persona estable",
    "Cuando pienso en las cosas que tengo entre manos me pongo nervioso y tenso"
]

# Ítems que deben invertirse (escalados 1-4)
items_stair_inv = [
    "Me siento bien",
    "Me siento “a gusto” conmigo mismo",
    "Me siento descansado",
    "Soy una persona tranquila, serena y calmada",
    "Soy feliz",
    "Me siento seguro",
    "Puedo decidirme rápidamente",
    "Me siento satisfecho",
    "Soy una persona estable"
]

# Función para invertir ítems en escala de 1 a 4
def invertir_stair(val):
    try:
        return 5 - int(val)
    except:
        return pd.NA

# Extraer subtabla
df_stair = df[items_stair].copy()

# Invertir los necesarios
for item in items_stair_inv:
    df_stair[item] = df_stair[item].apply(invertir_stair)

# Convertir a números
df_stair = df_stair.apply(pd.to_numeric, errors="coerce")

# Calcular puntaje total STAI-R
df["STAI_R"] = df_stair.sum(axis=1)

# Mostrar resultados
print(df[["respondent_id", "STAI_R"]])
#Sensory Suggestibility Scale (SSS)
# Lista de ítems escritos tal como aparecen en el archivo
items_sss = [
    "La opinión de los demás cuenta mucho para mí.",
    "Puedo imaginar cosas de forma clara y nítida.",
    "Me dejo llevar por los demás.",
    "Es fácil para mí contagiarme del estado de ánimo de los otros.",
    "Soy una persona sugestionable.",
    "Tengo ideas o pensamientos supersticiosos.",
    "Me suelen afectar las películas de terror.",
    "Cuando me concentro en algo, puedo quedarme absorto/a.",
    "Soy una persona impresionable.",
    "Cuando me concentro en mis pensamientos, pierdo fácilmente la noción del tiempo.",
    "Cuando escucho la música que me gusta, me dejo llevar por ella hasta el punto de que me olvido de lo demás.",
    "El sonido de una voz puede ser tan fascinante para mí que puedo continuar escuchándola y olvidarme de lo que me rodea.",
    "Tengo facilidad para concentrarme en la tarea que esté haciendo.",
    "Mientras veo una película, un programa de TV, o una obra de teatro, puedo llegar a estar tan implicado/a, que me olvido de mí mismo y de mi entorno y experimento la trama como si fuera real o yo formara parte de ella.",
    "Puedo recordar ciertas experiencias pasadas de mi vida con tal claridad y realismo, que es como si las estuviera viviendo otra vez.",
    "Fantaseo acerca de las cosas que me ocurren o que me gustaría que me pasaran.",
    "Sueño despierto/a.",
    "Las películas emotivas me hacen llorar fácilmente.",
    "Cambio de opinión con facilidad.",
    "Tiendo a creer lo que me dicen los demás.",
    "Hay personas que me fascinan al primer golpe de vista.",
    "Dejo que determinadas personas influyan en mí más de lo que considero conveniente."
]

# Crear columna con puntaje total
df["SSS_total"] = df[items_sss].sum(axis=1)

# (Opcional) Subescalas
sss_fantaseo = [items_sss[i] for i in [1, 13, 14, 15, 16]]
sss_absorcion = [items_sss[i] for i in [7, 8, 9, 10, 12]]
sss_emocional = [items_sss[i] for i in [6, 17]]
sss_influenciabilidad = [items_sss[i] for i in [0, 2, 3, 4, 5, 11, 18, 19, 20, 21]]

df["SSS_fantaseo"] = df[sss_fantaseo].sum(axis=1)
df["SSS_absorcion"] = df[sss_absorcion].sum(axis=1)
df["SSS_emocional"] = df[sss_emocional].sum(axis=1)
df["SSS_influenciabilidad"] = df[sss_influenciabilidad].sum(axis=1)
#%%
# RCTQ – Racing and Crowded Thoughts Questionnaire (Whelner, 2018)
# Ítems escritos tal como aparecen en archivo
items_rctq = [
    "Tengo demasiados pensamientos al mismo tiempo.",
    "Mis pensamientos corren a 200km/h.",
    "Mis pensamientos se enredan y se mezclan.",
    "Los pensamientos se acumulan en mi cabeza.",
    "Mis pensamientos cambian de tema constantemente.",
    "Cuando hablo, siento menos angustia por el flujo de pensamientos en mi mente.",
    "Mis pensamientos despegan por sí solos.",
    "Hay una sucesión de pensamientos en mi mente, saltando de uno a otro con increíble facilidad.",
    "Muchos pensamientos surgen y cruzan mi mente al mismo tiempo.",
    "La intensidad de mi actividad mental es insoportable.",
    "Mi mente 'salta' de un pensamiento a otro sin cesar.",
    "Cada objeto, cada detalle a mi alrededor da lugar a un nuevo pensamiento.",
    "Mi cerebro no puede manejar todos estos pensamientos que surgen al mismo tiempo.",
    "Me siento angustiado en mi vida diaria por la gran cantidad de pensamientos o por la velocidad de los pensamientos en mi mente.",
    "No puedo detener el mecanismo que genera todos estos pensamientos en mi cabeza.",
    "En cualquier momento, una gran cantidad de pensamientos van y vienen en mi cabeza.",
    "Mis pensamientos corren cuando mi atención no está capturada por una actividad.",
    "Mis pensamientos desbordan: es como una sobrecarga.",
    "Mi cerebro se mueve más rápido que mi cuerpo.",
    "En cualquier momento, nuevos pensamientos brotan de la nada en mi mente.",
    "Todo lo que escucho o veo da lugar inmediatamente a un nuevo pensamiento.",
    "No hay suficiente tiempo para comprender el significado de un pensamiento, ya que inmediatamente surgen nuevos.",
    "Mantenerse enfocado en medio de esta sobrecarga de pensamientos es una lucha constante.",
    "Los pensamientos se amontonan en mi cabeza.",
    "Un pensamiento lleva inmediatamente a otro, que lleva a otro, y a otro...",
    "Mis pensamientos vuelan en todas direcciones.",
    "Me resulta difícil expresarme debido a la cantidad o la velocidad de mis pensamientos.",
    "Mis pensamientos corren demasiado rápido.",
    "Mi hiperactividad mental es agotadora.",
    "No puedo reducir o disminuir el flujo de pensamientos en mi cabeza.",
    "Mis pensamientos a menudo me alejan mucho de mi idea inicial.",
    "Cuando mis pensamientos corren, me desconecto de todo a mi alrededor.",
    "Mis pensamientos chocan entre sí en mi cabeza.",
    "Hay un desfile permanente de pensamientos en mi mente: uno tras otro, sin cesar."
]

# Subescalas por índice (respetando el orden)
items_racing = [items_rctq[i] for i in [1, 4, 6, 10, 12, 15, 19, 24, 26, 27, 29]]
items_crowded = [items_rctq[i] for i in [0, 2, 3, 7, 8, 9, 11, 13, 14, 16, 18, 21, 22, 23, 28, 31, 32, 33]]
items_overactivation = [items_rctq[i] for i in [5, 17, 20, 25, 30]]

# Asegurar que todas las respuestas sean numéricas
df_rctq = df[items_rctq].apply(pd.to_numeric, errors="coerce")

# Calcular puntajes
df["RCTQ_total"] = df_rctq.sum(axis=1)
df["RCTQ_racing"] = df[items_racing].sum(axis=1)
df["RCTQ_crowded"] = df[items_crowded].sum(axis=1)
df["RCTQ_overactivation"] = df[items_overactivation].sum(axis=1)

# Mostrar resultados
print(df[["respondent_id", "RCTQ_total", "RCTQ_racing", "RCTQ_crowded", "RCTQ_overactivation"]])

# Guardar el DataFrame actualizado
df.to_csv("escalas Antesala puntuadas.csv", index=False)

# import pdb; pdb.set_trace()
# Si deseas guardar el archivo con los puntajes calculados en un nuevo archivo Excel

df.to_csv("escalas Antesala puntuadas.csv")

# %%
#ESCALAS PRE EXPERIMENTAL 
# STAI-E
# Crear una copia del dataframe para trabajar esta escala
df = pd.read_csv('Encuesta pre-experimental.csv', header=1)
                 
df_staie = df.copy()

# Reemplazo de respuestas textuales solo en las columnas de interés
respuestas_staie = {
    "Nada": 1,
    "Un poco": 2,
    "Bastante": 3,
    "Mucho": 4
}

# Ítems del STAI-E
items_staie = [
    'Me siento calmado',
    'Me siento seguro',
    'Estoy tenso',
    'Me siento disgustado',
    'Me siento “a mis anchas”',
    'Me siento alterado',
    'En este momento estoy preocupado por algún posible problema',
    'Me siento satisfecho',
    'Me siento asustado',
    'Me siento cómodo',
    'Tengo confianza en mí mismo',
    'Me siento nervioso',
    'Me siento agitado',
    'Me siento indeciso',
    'Me siento tranquilo',
    'Me siento “a gusto”',
    'Estoy preocupado',
    'Me siento aturdido',
    'Me siento equilibrado',
    'Me siento bien'
]

# Ítems que se invierten
items_staie_inv = [
    "Me siento calmado",
    "Me siento seguro",
    "Me siento “a mis anchas”",
    "Me siento satisfecho",
    "Me siento cómodo",
    "Tengo confianza en mí mismo",
    "Me siento tranquilo",
    "Me siento “a gusto”",
    "Me siento equilibrado",
    "Me siento bien"
]

# Reemplazo solo en columnas STAI-E
df_staie[items_staie] = df_staie[items_staie].replace(respuestas_staie)

# Invertir los ítems necesarios
def invertir_4(val):
    try:
        return 5 - int(val)
    except:
        return pd.NA

for col in items_staie_inv:
    df_staie[col] = df_staie[col].apply(invertir_4)
# Asegurarse que todo sea numérico
df_staie = df_staie[items_staie].apply(pd.to_numeric, errors="coerce")

# Calcular puntaje total
df["STAI_E"] = df_staie.sum(axis=1)
print(df[["STAI_E"]])
df.to_csv("escalas pre-experimental puntuadas.csv", index=False)

# PANAS
# Crear una copia del dataframe para esta escala
df_panas = df.copy()

# Reemplazo de respuestas textuales para PANAS
df_panas = df_panas.replace({
    "Muy ligeramente o nada en absoluto": 1,
    "Un poco": 2,
    "Moderadamente": 3,
    "Bastante": 4,
    "Mucho": 5,
    "Extremadamente": 6
})

# Ítems PANAS – tal como están en tu encuesta
items_pa = [
    "Interesado",
    "Excitado",
    "Fuerte",
    "Entusiasmado",
    "Orgulloso",
    "Alerta",
    "Inspirado",
    "Decidido",
    "Atento",
    "Activo"
]

items_na = [
    "Afligido",
    "Disgustado",
    "Culpable",
    "Asustado",
    "Hostil",
    "Irritable",
    "Avergonzado",
    "Nervioso",
    "Intranquilo",
    "Temeroso"
]

# Calcular subescalas
df_panas = df_panas.apply(pd.to_numeric, errors="coerce")
df["PANAS_PA"] = df_panas[items_pa].sum(axis=1)
df["PANAS_NA"] = df_panas[items_na].sum(axis=1)

# Mostrar primeros resultados
print(df[["PANAS_PA", "PANAS_NA"]])

# Guardar resultados actualizados
df.to_csv("escalas pre-experimental puntuadas.csv", index=False)
# %%
#PSS
# Crear una copia del DataFrame original
df_pss = df.copy()

# Diccionario de reemplazo para ítems directos
respuestas_pss = {
    "Nunca": 0,
    "Casi Nunca": 1,
    "De vez en cuando": 2,
    "A menudo": 3,
    "Muy a menudo": 4,
}

# Diccionario de reemplazo para ítems invertidos
respuestas_pssinv = {
    "Nunca": 4,
    "Casi Nunca": 3,
    "De vez en cuando": 2,
    "A menudo": 1,
    "Muy a menudo": 0,
}

# Lista de ítems de la escala PSS
items_pss = [
    "En el último mes, ¿con qué frecuencia ha estado afectado por algo que ha ocurrido inesperadamente?",
    "En el último mes, ¿con qué frecuencia se ha sentido incapaz de controlar las cosas importantes en su vida?",
    "En el último mes, ¿con qué frecuencia se ha sentido nervioso o estresado?",
    "En el último mes, ¿con qué frecuencia ha manejadocon éxito los pequeños problemas irritantes de la vida?",
    "En el último mes, ¿con qué frecuencia ha sentido que ha afrontado efectivamente los cambios importantes que han estado ocurriendo en su vida?",
    "En el último mes, ¿con qué frecuencia ha estado seguro sobre su capacidad para manejar sus problemas personales?",
    "En el último mes, ¿con qué frecuencia ha sentido que las cosas le van bien?",
    "En el último mes, ¿con qué frecuencia ha sentido que no podía afrontar todas las cosas que tenía que hacer?",
    "En el último mes, ¿con qué frecuencia ha podido controlar las dificultades de su vida?",
    "En el último mes, ¿con qué frecuencia se ha sentido al control de todo?",
    "En el último mes, ¿con qué frecuencia ha estado enfadado porque las cosas que le han ocurrido estaban fuera de su control?",
    "En el último mes, ¿con qué frecuencia ha pensado sobre las cosas que le quedan por lograr?",
    "En el último mes, ¿con qué frecuencia ha podido controlar la forma de pasar el tiempo?",
    "En el último mes, ¿con qué frecuencia ha sentido que las dificultades se acumulan tanto que no puede superarlas?"
]

# Lista de ítems que se puntúan de manera invertida
items_pss_inv = [
    "En el último mes, ¿con qué frecuencia ha manejadocon éxito los pequeños problemas irritantes de la vida?",
    "En el último mes, ¿con qué frecuencia ha sentido que ha afrontado efectivamente los cambios importantes que han estado ocurriendo en su vida?",
    "En el último mes, ¿con qué frecuencia ha estado seguro sobre su capacidad para manejar sus problemas personales?",
    "En el último mes, ¿con qué frecuencia ha sentido que las cosas le van bien?",
    "En el último mes, ¿con qué frecuencia ha podido controlar las dificultades de su vida?",
    "En el último mes, ¿con qué frecuencia se ha sentido al control de todo?",
    "En el último mes, ¿con qué frecuencia ha podido controlar la forma de pasar el tiempo?"
]

# Reemplazar respuestas por valores numéricos según correspondan (directo o invertido)
for col in items_pss:
    if col in items_pss_inv:
        df_pss[col] = df_pss[col].replace(respuestas_pssinv)
    else:
        df_pss[col] = df_pss[col].replace(respuestas_pss)

# Asegurar que todos los datos son numéricos (y manejar errores silenciosamente)
df_pss = df_pss[items_pss].apply(pd.to_numeric, errors="coerce")

# Calcular el puntaje total de la escala PSS
df["PSS"] = df_pss.sum(axis=1)

# Guardar el DataFrame con la nueva columna PSS
df.to_csv("escalas pre-experimental puntuadas.csv", index=False)

# Imprimir los puntajes de PSS
print(df[["PSS"]])

# %%
#GSQS
# GSQS-15
# Crear copia del dataframe para esta escala
df_gsqs = df.copy()

# Reemplazo de respuestas textuales por valores numéricos (Likert 1–6)
respuestas_gsqs = {
    "Totalmente en Desacuerdo": 1,
    "Algo en Desacuerdo": 2,
    "En Desacuerdo": 3,
    "Algo de Acuerdo": 4,
    "De Acuerdo": 5,
    "Totalmente de Acuerdo": 6
}

# Lista de ítems del GSQS-15 
items_gsqs = [
    "La pasada noche dormí profundamente.",
    "Creo que la pasada noche dormí mal.",
    "Ayer por la noche tardé más de media hora en dormirme.",
    "Esta noche me he despertado varias veces.",
    "Al despertarme esta mañana, me sentía cansado/a.",
    "Creo que la pasada noche no dormí lo suficiente.",
    "Me he levantado en mitad de la noche.",
    "Me he sentido descansado/a tras despertarme esta mañana.",
    "Creo que la pasada noche sólo dormí un par de horas.",
    "Creo que he dormido bien esta última noche.",
    "Esta noche no he pegado ojo.",
    "Esta noche no me ha costado quedarme dormido/a.",
    "Después de despertarme la pasada noche, me costó volver a dormir.",
    "Esta noche he dado vueltas y vueltas toda la noche.",
    "Esta noche no he podido dormir más de 5 horas."
]

# Ítems que indican buen sueño y se puntúan de forma invertida
items_gsqs_inv = [
    "La pasada noche dormí profundamente.",
    "Me he sentido descansado/a tras despertarme esta mañana.",
    "Creo que he dormido bien esta última noche.",
    "Esta noche no me ha costado quedarme dormido/a."
]

# Reemplazar respuestas textuales
df_gsqs[items_gsqs] = df_gsqs[items_gsqs].replace(respuestas_gsqs)

# Invertir los ítems positivos (bueno = menor puntuación)
def invertir_gsqs_likert6(val):
    try:
        return 7 - int(val)
    except:
        return pd.NA

for col in items_gsqs_inv:
    df_gsqs[col] = df_gsqs[col].apply(invertir_gsqs_likert6)

# Asegurar que todo sea numérico
df_gsqs = df_gsqs[items_gsqs].apply(pd.to_numeric, errors="coerce")

# Calcular puntaje total (mayor = peor calidad de sueño)
df["GSQS_15"] = df_gsqs.sum(axis=1)

# Mostrar primeros resultados
print(df[["GSQS_15"]])

# Guardar en el mismo archivo
df.to_csv("escalas pre-experimental puntuadas.csv", index=False)

# %%
#ESCALAS POST EXPERIMENTAL 
# IMI
#!!!!!!!!!!
#CHEQUEAR OPCIONES DE RESPUESTA Y SI ESTAN BIEN PUNTUADAS
#!!!!!!!!!!
# Cargar archivo
df = pd.read_csv("Encuesta post-experimental - Encuesta post-experimental.csv", header=1)

df_imi = df.copy()

# Ítems tal como están en tu encuesta
items_imi = [
    "Participé en este proyecto voluntariamente",
    "Creo que haber hecho este proyecto fue útil para mejorar la concentración.",
    "Este proyecto fue divertido.",
    "Realmente no tuve elección sobre participar en este proyecto.",
    "Disfruté mucho haciendo este proyecto.",
    "Hice este proyecto porque quería hacerlo.",
    "Creo que este es un proyecto importante.",
    "Pienso que fue un proyecto muy aburrido.",
    "Es posible que este proyecto pueda mejorar mis hábitos de estudio.",
    "Pienso que este proyecto fue muy interesante.",
    "Estoy dispuesto a hacer este proyecto nuevamente porque creo que es algo útil.",
    "Yo describiría este proyecto como muy agradable.",
    "Creo que haber hecho este proyecto fue beneficioso para mí.",
    "Creo que haber realizado este proyecto puede ayudarme a mejorar en mis estudios.",
    "Al participar en este proyecto sentí que fue mi elección.",
    "Yo estaría dispuesto a hacer este proyecto otra vez porque tiene valor para mí.",
    "Sentí que no era mi elección participar en este proyecto."
]

# Ítems invertidos
items_imi_inv = [
    "Realmente no tuve elección sobre participar en este proyecto.",
    "Pienso que fue un proyecto muy aburrido.",
    "Sentí que no era mi elección participar en este proyecto."
]

# Reemplazar respuestas textuales por puntajes
respuestas_imi = {
    "No es cierto en absoluto": 1,
    "Algo en desacuerdo": 2,
    "Algo cierto": 3,
    "De acuerdo": 4,
    "Muy cierto": 5,
    "Totalmente cierto": 6
}

# Solo en columnas de interés
df_imi[items_imi] = df_imi[items_imi].replace(respuestas_imi)

# Convertir todo a número (incluye los que ya venían como "6", etc.)
df_imi[items_imi] = df_imi[items_imi].apply(pd.to_numeric, errors="coerce")

# Inversión
def invertir_imi(val):
    try:
        return 7 - int(val)
    except:
        return pd.NA

for col in items_imi_inv:
    df_imi[col] = df_imi[col].apply(invertir_imi)

# Calcular puntaje total
df["IMI"] = df_imi[items_imi].sum(axis=1)

# Guardar resultados
df.to_csv("escalas post-experimental puntuadas.csv", index=False)

# Verificar resultados
print(df[["IMI"]])

# DEQ - Drug Effects Questionnaire
#CHEQUEAR!!! Se hace un promedio de las respuestas, no se si es lo que se necesita 
df_deq = df.copy()

# Lista de ítems DEQ tal como aparecen en el archivo
items_deq = [
    "¿SIENTE algún efecto del medicamento en este momento?",
    "¿Se siente \"DROGADO/MEDICADO\" en este momento?",
    "¿LE DESAGRADA alguno de los efectos que siente en este momento?",
    "¿LE AGRADA alguno de los efectos que siente en este momento?",
    "¿Desea MÁS de la droga que tomó, en este momento?"
]

# Asegurar que los valores sean numéricos
df_deq = df_deq[items_deq].apply(pd.to_numeric, errors="coerce")

# Calcular puntaje total como promedio (puede cambiarse a suma si querés)
df["DEQ_total"] = df_deq.mean(axis=1)

# Ver resultados
print(df[["DEQ_total"]])
# Guardar el archivo actualizado
df.to_csv("escalas post-experimental puntuadas.csv", index=False)

# %%
