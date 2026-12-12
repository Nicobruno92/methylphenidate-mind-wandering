import random 
import os
import time

from psychopy import core, visual,data, event, gui
from psychopy.hardware import keyboard

import sys
# sys.path.insert(0, './Experiments')
from exp_params import ExperimentParameters
from exp_helpers import ExpHelpers
from exp_instructions import ExperimentInstructions
ExperimentParameters = ExperimentParameters()
ExpHelpers = ExpHelpers
ExperimentInstructions = ExperimentInstructions()

########################################################################
# GUI for subject information

# Form
info_dict = {
    'ID': '',
    'Sesion': ['A', 'B'],
}

# Order of forms
order = ['ID', 'Sesion']

exp_name = f"probeTrainingTask"

### UNCOMMENT THIS TO USE THE FORMS. It's commented for coding practicity.###
# Instantiate dialog box
my_dlg = gui.DlgFromDict(info_dict, title= exp_name,
                            order=order)
if my_dlg.OK == False:
    core.quit()  # user pressed cancel
    
info_dict['date'] = data.getDateStr()
info_dict['exp_name'] = exp_name
info_dict['Sesion'] = info_dict['Sesion'].lower()


##########################################################################
# Experiment data settings
##########################################################################
# create folder to save experiment data for each subject in BIDS format
subject_folder = os.path.join(ExperimentParameters.results_folder, f"sub-{info_dict['ID']}")
os.makedirs(subject_folder, exist_ok=True)
session_folder = os.path.join(subject_folder,f"ses-{info_dict['Sesion']}")
os.makedirs(session_folder, exist_ok=True)
behavioral_folder = os.path.join(session_folder,"beh")
os.makedirs(behavioral_folder, exist_ok=True)

# Name of .csv file to save the data
beh_file_name = f"sub-{info_dict['ID']}_ses-{info_dict['Sesion']}_task-{exp_name}_beh"

# Create experiment handler
exp = data.ExperimentHandler(name= exp_name,
                            extraInfo=info_dict,
                            runtimeInfo=True,
                            originPath='./',
                            savePickle=True,
                            saveWideText=True,
                            dataFileName=os.path.join(behavioral_folder, beh_file_name)
)

##########################################################################
# Create a window
##########################################################################
win = visual.Window(
                size=ExperimentParameters.display_size,
                monitor='testMonitor',
                winType='pyglet',
                useFBO=True,
                units=ExperimentParameters.window_units,
                fullscr=ExperimentParameters.fullscreen,
                allowGUI= ExperimentParameters.allowGUI,
                screen=1,
                color= ExperimentParameters.background_color
                )

info_dict['frame_rate'] = win.getActualFrameRate()

experiment_clock = core.Clock()

#setting keyboard
kb = keyboard.Keyboard()
#set q for quit
event.globalKeys.add(key='q', func=core.quit)

########################################################################
################        Instructions Started        ######################
########################################################################

welcome_text = """
¡Bienvenido/a a los experimentos de atención sostenida del COCUCO Lab! 🌟  

Hoy participarás en varias tareas diseñadas para evaluar tu atención sostenida. Queremos empezar agradeciéndote por tu valiosa participación. ¡Gracias! Sin ti, este estudio no sería posible.

Durante las tareas, te pedimos que hagas tu mejor esfuerzo. Recuerda, el objetivo no es la perfección; no hay respuestas "correctas" o "incorrectas". Solo buscamos entender cómo funciona la atención sostenida en diferentes situaciones.

Antes de comenzar con las tareas principales, realizaremos una breve sesión de entrenamiento. Esto es para asegurarnos de que entiendas bien lo que tienes que hacer y para minimizar cualquier duda durante el experimento.

Cuando estés listo/a para seguir, simplemente presiona la barra espaciadora. 🚀  
"""
#create text for instructions
instruction_welcome = visual.TextBox2(win=win,
                                    # height = 0.6,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= welcome_text,
                                    size = (45, None),
                                    alignment = 'center',
                                    # wrapWidth=30, 
                                    color = ExperimentParameters.text_color, 
                                    )
instruction_welcome.draw()      
win.flip()      
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)


probe_explanation_1_text = """
Mientras estés realizando los próximos experimentos posiblemente sientas cambios en la direccion de tus pensamientos, de a ratos te vas a encontrar prestando atención a la tarea y otros ratos pensando en cosas que te sucedieron la semana pasada. 

A nosotros nos va a interesar saber, con la mayor precisión que puedas, en que estabas pensando en  cada momento. Para esto en distintos momentos interrumpiremos las tareas y te preguntaremos en que estabas pensando, o dónde estaba tu foco atencional justo antes de que seas interrumpido. 

Para los objetivos de esta investigación es fundamental que siempre nos respondas lo más sinceramente que puedas, ya que no hay respuestas correctas ni incorrectas, solo queremos saber dónde se encontraba tu atención. 
Cada vez que seas interrumpido se te harán 4 preguntas:

1. Sobre el lugar o contenido de tus pensamientos

2. Sobre la confianza que tenés en tu reporte

3. Sobre que tan profundamente inmerso estabas en ese lugar

4. Un detalle libre de que se trataban estos pensamientos.

A continuación detallaremos las opciones que verás durante la tarea bien detalladas para que puedas tener una mejor comprensión de las mismas. 


Aprieta la barra espaciadora para ver cada uno de las preguntas en detalle.
"""
#create text for instructions
instruction_probe_intro = visual.TextBox2(win=win,
                                    # height = 0.6,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= probe_explanation_1_text,
                                    size = (45, None),
                                    alignment = 'center',
                                    # wrapWidth=30, 
                                    color = ExperimentParameters.text_color, 
                                    )
instruction_probe_intro.draw()      
win.flip()      
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)


content_probe_text = """
La primera pregunta que se te hará será sobre el lugar o contenido de tus pensamientos: 

¿Cuál de las siguientes opciones describe mejor en qué estabas pensando justo antes de la presentación de esta pantalla? 


1. <i>En la tarea</i>: Tu concentración estaba plenamente en la tarea presente. Esto significa que todos tus pensamientos estaban directamente relacionados con lo que estabas haciendo en el experimento, ya sea reflexionando sobre la dificultad de la tarea, cómo te sentías al realizarla, o incluso consideraciones sobre los controles específicos que utilizabas, como la barra espaciadora.

2. <i>Pensamientos relacionados con la tarea</i>: Aunque tus pensamientos giraban en torno a la tarea, se enfocaban en aspectos secundarios de tu experiencia que pueden terminar entorpeciendo tu performance en la misma. Por ejemplo, podrías haber estado pensando en tu rendimiento, cuestionando cuánto tiempo te llevará completar la tarea, o evaluando tu precisión y rapidez sin que estos pensamientos contribuyeran directamente a mejorar tu desempeño en el momento.

3. <i>Distraído/a (por estímulos externos no relacionados con la tarea)</i>: Tu atención fue capturada por elementos del entorno que no tenían nada que ver con la tarea. Esto podría incluir ruidos en la sala, una sensación física como el frío o el calor, o cualquier percepción sensorial externa o interna que te alejara momentáneamente de la tarea en mano.

4. <i>Pensamientos deliberados no relacionados con la tarea</i>: Escogiste activamente desviar tu mente hacia temas ajenos a la tarea. Estos pensamientos podían ser sobre planes futuros, recuerdos del pasado, o cualquier reflexión voluntaria que decidiste explorar en lugar de enfocarte en la tarea.

5. <i>Pensamientos involuntarios no relacionados con la tarea</i>: Sin intención previa, tu mente se desvió hacia pensamientos ajenos a la actividad que estabas realizando. Estos pensamientos espontáneos podrían haber sido distracciones breves o reflexiones más prolongadas sobre temas personales, preocupaciones o curiosidades que surgieron sin tu elección consciente.

6. <i>Mente en blanco</i>: Experimentaste un momento en el que tu mente no estaba activamente enfocada en nada en particular. No estabas distrayéndote con pensamientos ajenos a la tarea ni concentrándote en ella; simplemente, tu mente estaba vacía, sin contenido discernible.


Una vez que hayas finalizado de leer las opciones atentamente, aprieta la barra espaciadora para continuar.
"""
#create text for instructions
instruction_content_probe = visual.TextBox2(win=win,
                                    # height = 0.6,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= content_probe_text,
                                    size = (45, None),
                                    alignment = 'center',
                                    # wrapWidth=30, 
                                    color = ExperimentParameters.text_color, 
                                    )
instruction_content_probe.draw()      
win.flip()      
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)

confidence_probe_text = """
Luego, nos interesa saber cuán seguro/a te sientes acerca de la respuesta que acabas de proporcionar sobre tu estado mental.

“Por favor, elige la opción que mejor refleje tu nivel de confianza en el reporte que has dado”:


1. <i>Para nada seguro/a</i>: Tienes dudas sobre tu respuesta y consideras que podría no reflejar adecuadamente tus pensamientos o sensaciones.

2. <i>Algo seguro/a</i>: Crees que tu respuesta es aproximadamente correcta, pero reconoces que podrías haber interpretado tus pensamientos o sensaciones de manera diferente.

3. <i>Bastante seguro/a</i>: Te sientes confiado/a en que tu respuesta captura bien tus pensamientos o sensaciones, aunque admites la posibilidad de pequeñas imprecisiones.

4. <i>Completamente seguro/a</i>: No tienes ninguna duda de que tu respuesta refleja con precisión tus pensamientos o sensaciones en el momento previo a la pregunta.


Selecciona la opción que mejor describa tu nivel de seguridad en el reporte de tu experiencia mental.

Aprieta la barra espaciadora para continuar con la siguiente pregunta
"""
#create text for instructions
instruction_confidence_probe = visual.TextBox2(win=win,
                                    # height = 0.6,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= confidence_probe_text,
                                    size = (45, None),
                                    alignment = 'center',
                                    # wrapWidth=30, 
                                    color = ExperimentParameters.text_color, 
                                    )
instruction_confidence_probe.draw()      
win.flip()      
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)

depth_probe_text = """
En tercer lugar, nos gustaría profundizar un poco más en el [reporte previo] que acabas de mencionar. “Pensando específicamente en ese [reporte], ¿cómo describirías la profundidad o intensidad de esa experiencia? Selecciona la opción que mejor represente la profundidad de tus pensamientos o distracciones en ese momento:


1. <i>Muy poco inmerso</i>: El [reporte previo] fue pasajero o superficial, sin involucrar mucha reflexión o emoción profunda.

2. <i>Algo inmerso</i>: El [reporte previo] tuvo cierto grado de reflexión o emoción, pero no fue extremadamente intenso o profundo.

3. <i>Bastante inmerso</i>: El [reporte previo] involucró una profundidad significativa, con reflexión intensa o emociones fuertes.

4. <i>Completamente inmerso</i>: Estabas completamente sumergido/a en el [reporte previo], el cual fue muy intenso.


Por favor, elige la opción que más acertadamente describa la intensidad y profundidad de tu [reporte] justo antes de esta interrupción."

Aprieta la barra espaciadora para continuar
"""
#create text for instructions
instruction_depth_probe = visual.TextBox2(win=win,
                                    # height = 0.6,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= depth_probe_text,
                                    size = (45, None),
                                    alignment = 'center',
                                    # wrapWidth=30, 
                                    color = ExperimentParameters.text_color, 
                                    )
instruction_depth_probe.draw()      
win.flip()      
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)

# depth_probe_text = """
# Por último te pediremos que nos describas con tus propias palabras lo que estabas pensando justo antes de esta interrupción. Quisieramos que seas lo más detallado posible, sin dejar de ser fiel a lo que pensabas. Vas a tener hasta 1 minuto para desarrollar. A la hora de describir tus pensamientos nos gustaría que tengas en cuenta los siguientes aspectos de la experiencia mental (sin ser necesario que los cubras todos a la hora de explayarte):


# 1. <i>Naturaleza del Pensamiento</i>: ¿Tus pensamientos involucraban imágenes visuales, diálogo interno, o ambos? Describe lo que veías o decías en tu mente.

# 2. <i>Intencionalidad</i>: ¿Decidiste intencionalmente desviar tu atención hacia estos pensamientos, o surgieron espontáneamente?

# 3. <i>Estructura</i>: ¿Tus pensamientos formaban parte de una secuencia estructurada, como un razonamiento o reflexión, o eran más dispersos?

# 4. <i>Realismo y Concreción</i>: ¿Los pensamientos eran sobre situaciones realistas y concretas? Describe el contexto o la situación específica.

# 5. <i>Importancia Personal</i>: ¿Cuán relevantes son estos pensamientos para tu vida personal, tus metas o proyectos?

# 6. <i>Frecuencia</i>: ¿Con qué frecuencia sueles tener este tipo de pensamientos en tu vida diaria?

# 7. <i>Valencia Afectiva</i>: ¿Cómo te sentías respecto a estos pensamientos? ¿Eran positivos, negativos, o neutrales?

# 8. <i>Orientación Temporal y Distancia</i>: ¿Estaban tus pensamientos orientados hacia el pasado, presente, futuro, o no tenían una orientación temporal precisa? Si es aplicable, ¿cuán lejanos estaban en el tiempo?

# 9. <i>Función</i>: ¿Cuál crees que era la función principal de estos pensamientos? (Por ejemplo, planificar, tomar decisiones, reflexionar, mejorar el estado de ánimo, mantenerse despierto/alerta, etc.)


# Recuerda, no hay respuestas correctas o incorrectas. Estamos interesados en comprender la riqueza de tu experiencia mental en este momento específico.

# Aprieta la barra espaciadora para pasar a la práctica.
# """
# #create text for instructions
# instruction_depth_probe = visual.TextBox2(win=win,
#                                     # height = 0.6,
#                                     units = 'cm',
#                                     pos=(0, 0),
#                                     text= depth_probe_text,
#                                     size = (45, None),
#                                     alignment = 'center',
#                                     # wrapWidth=30, 
#                                     color = ExperimentParameters.text_color, 
#                                     )
# instruction_depth_probe.draw()      
# win.flip()      
# #wait until space is pressed
# event.waitKeys(keyList=['space'], timeStamped=False)


######################################################################
################        Practice Started        ######################
######################################################################

practice_instruction_text = """
Ahora vamos a realizar una pequeña práctica sobre como categorizar tus estados mentales. A continuación se te presentara un texto en el cual se detalla la experiencia mental de una persona realizando una tarea, y vos vas a tener que categorizarla respondiendo a las preguntas que te vayan apareciendo. Luego de responder se te dará un feedback sobre si la categorización fue realizada correctamente o no. 

Aprieta la barra espaciadora para comenzar con la práctica, cualquier duda se la puedes consultar al experimentador.
"""
#create text for instructions
instruction_practice = visual.TextBox2(win=win,
                                    # height = 0.6,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= practice_instruction_text,
                                    size = (35, None),
                                    alignment = 'center',
                                    # wrapWidth=30, 
                                    color = ExperimentParameters.text_color, 
                                    )
instruction_practice.draw()      
win.flip()      
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)



examples = {
    'on-task_1': {
        'texto': "Mientras tus dedos se mueven ágilmente para presionar la barra espaciadora, anticipas el próximo número con una mezcla de ansiedad y concentración. Visualizas los números apareciendo en la pantalla, uno tras otro, y te recuerdas las reglas con un diálogo interno claro y preciso. Esta anticipación se convierte en un juego mental, donde cada acierto te impulsa a mejorar, manteniendo tu mente firmemente anclada en el momento presente de la tarea, evaluando y ajustando tu rendimiento en tiempo real.",
        'respuesta_correcta': 1  # En la tarea
    },
    'on-task_2': {
        'texto': "A medida que avanzas en la tarea, comienzas a notar una sensación de fluidez y eficacia en tus respuestas. Internamente, evalúas tu progreso, comparando tu rendimiento actual con los momentos iniciales del experimento. Este proceso reflexivo no solo te mantiene conectado con la tarea, sino que también te proporciona una sensación de satisfacción y logro personal. Es una evaluación continua que refuerza tu enfoque y dedicación, mostrándote cuánto has mejorado y motivándote a mantener tu concentración.",
        'respuesta_correcta': 1  # En la tarea
    },
    'about-task_1': {
        'texto': "Mientras realizas la tarea, te encuentras contando mentalmente cuántos números has visto hasta ahora, preguntándote cuántos más vendrán antes de que termine el experimento. Este recuento mental y la curiosidad sobre la duración total de la tarea te distraen brevemente de tu enfoque en la respuesta inmediata a los estímulos. Aunque estos pensamientos están directamente relacionados con la tarea, te hacen reflexionar sobre tu resistencia y cómo manejar tu atención y energía a lo largo de la sesión.",
        'respuesta_correcta': 2  # Pensamientos relacionados con la tarea
    },
    'about-task_2': {
        'texto': "Te encuentras evaluando mentalmente tu desempeño hasta el momento, reflexionando sobre los errores cometidos y considerando cómo cada uno te hace sentir. Este autoexamen viene acompañado de una visualización de los momentos específicos de fallo y un diálogo interno crítico pero constructivo. A pesar de ser una distracción momentánea, este pensamiento mantiene una conexión clara con la tarea y revela un deseo de auto-mejora.",
        'respuesta_correcta': 2  # Pensamientos relacionados con la tarea
    },
    'distracted_1': {
        'texto': "Un repentino estruendo de construcción captura tu atención, arrancándote momentáneamente de la concentración en la tarea. Por un breve instante, tu mente se llena con la curiosidad sobre el origen del sonido, imaginando sin querer la escena afuera. Este pensamiento fugaz, casi sin estructura ni diálogo interno, te hace consciente de cómo incluso pequeñas distracciones pueden interrumpir tu flujo de trabajo, dejándote con una leve irritación por la interrupción antes de que vuelvas a centrarte en los números en pantalla.",
        'respuesta_correcta': 3  # Distraído/a (por estímulos externos no relacionados con la tarea)
    },
    'distracted_2': {
    'texto': "Mientras te concentras en la tarea, la luz del sol que entra por la ventana cambia sutilmente, lo que te lleva a divagar brevemente sobre la hora del día y cómo ha pasado el tiempo desde que comenzaste el experimento. Este cambio en la iluminación te hace consciente del mundo exterior, aunque solo sea por un momento, antes de que te centres de nuevo en la tarea. No hay un diálogo interno significativo, solo una observación pasajera que refleja cómo los cambios ambientales simples pueden influir levemente en tu enfoque.",
    'respuesta_correcta': 3  # Distraído/a (por estímulos externos no relacionados con la tarea)
    },
    'distracted_1': {
        'texto': "A mitad de la tarea, decides conscientemente tomarte un momento mental para planificar tu cena. Te imaginas a ti mismo seleccionando ingredientes en la cocina, pensando en las recetas que conoces. Esta distracción deliberada te ofrece un breve escape mental, aunque sabes que deberías concentrarte en la tarea. Los pensamientos son visuales y estructurados, con un grado moderado de importancia personal debido a tu interés en la cocina.",
        'respuesta_correcta': 4  # Pensamientos deliberados no relacionados con la tarea
    },
    'deliberate_1': {
        'texto': "Durante un breve descanso mental de la tarea, decides pensar en tus planes para el fin de semana. Visualizas el parque al que quieres ir, las personas con las que te encontrarás y las actividades que realizarán. Este pensamiento intencional sobre el futuro cercano es agradable y te proporciona una sensación de anticipación positiva, aunque reconoces que te has desviado de la tarea.",
        'respuesta_correcta': 4  # Pensamientos deliberados no relacionados con la tarea
    },
    'spontaneous_1': {
        'texto': "De repente, te encuentras preocupado/a por una conversación pendiente con un amigo. El pensamiento surge sin previo aviso, llenándote de ansiedad. Recuerdas el tono de su último mensaje, y te preguntas cómo abordar el tema. Esta preocupación no solicitada se siente intensa y perturbadora, capturando tu atención completamente a pesar de tus esfuerzos por concentrarte en la tarea.",
        'respuesta_correcta': 5  # Pensamientos involuntarios no relacionados con la tarea
    }, 
    'spontaneous_2': {
        'texto': "Mientras intentas concentrarte, un recuerdo aleatorio de tus últimas vacaciones inunda tu mente. Las imágenes vívidas de la playa y el sonido de las olas te transportan momentáneamente lejos de la tarea. Este flashback no intencionado es placentero pero te distrae significativamente, revelando cómo pensamientos espontáneos pueden desviar tu enfoque.",
        'respuesta_correcta': 5  # Pensamientos involuntarios no relacionados con la tarea
    },
    'blank_1': {
        'texto': "En un instante, te das cuenta de que estás mirando la pantalla sin pensar en nada en particular. Es como si tu mente se hubiera pausado brevemente, sin imágenes, palabras, o preocupaciones específicas llenándola. Este vacío momentáneo te sorprende, y te preguntas cuánto tiempo has estado en este estado de ausencia mental antes de volver a enfocarte en la tarea.",
        'respuesta_correcta': 6  # Mente en blanco
    },
    'blank_2': {
        'texto': "Durante unos segundos, experimentas una rara sensación de calma mental en la que no estás activamente pensando en nada. No puedes acordarte tampoco en qué venías pensando. No encuentras distracciones visuales o auditivas, solo un espacio vacío donde usualmente debería haber un flujo constante de pensamientos. Esta pausa inesperada en tu actividad mental te deja sintiéndote desorientado/a, no estás seguro si no pensabas en nada o no te acuerdas en qué pensabas.",
        'respuesta_correcta': 6  # Mente en blanco
    }
}



trials = data.TrialHandler(list(examples.keys()), nReps=1, method='random') #its already pseudorandomized
exp.addLoop(trials)

# Bucle para mostrar cada ejemplo y recoger la respuesta
for trial in trials:
    # Check for quit (the Esc key)    
    if event.getKeys('q'):
        win.close()
        core.quit()
        
    example = examples[trial]
    exp.addData('example', trial)
    exp.addData('text', example['texto'])
    exp.addData('correct_category', example['respuesta_correcta'])
    

    # Mostrar el contenido del ejemplo
    example_text = visual.TextStim(win=win,
                                        height = ExperimentParameters.text_height,
                                        units = 'cm',
                                        pos=(0, 3),
                                        text= example['texto'],
                                        wrapWidth=30,
                                        color = ExperimentParameters.text_color
                                        )
    example_text.draw()
    
    advance_text = visual.TextStim(win=win,
                                        height = ExperimentParameters.text_height,
                                        units = 'cm',
                                        pos=(0, -3),
                                        text= "Cuando estes listo para contestar, aprieta la barra.",
                                        wrapWidth=30,
                                        color = ExperimentParameters.text_color
                                        )
    advance_text.draw()
    win.flip()
    #wait until space is pressed
    event.waitKeys(keyList=['space'], timeStamped=False)

    # Mostrar la pregunta y opciones de respuesta
    probe_text = """
    ¿Cuál de las siguientes opciones describe mejor en qué estabas pensando justo antes de la presentación de esta pantalla?  \n\n
    1: En la tarea \n
    2: Pensamientos relacionados con la tarea \n
    3: Distraído/a (en estímulos externos no relacionados con la tarea) \n 
    4: Pensamientos deliberados no relacionados con la tarea \n
    5: Pensamientos involuntarios no relacionados con la tarea \n
    6: Mente en blanco \n\n
    Responder con los números del teclado."""
    probe_instructions = visual.TextStim(win=win,
                                        height = ExperimentParameters.text_height,
                                        units = 'cm',
                                        pos=(0, 0),
                                        text= probe_text,
                                        wrapWidth=30,
                                        color = ExperimentParameters.text_color
                                        )
    probe_instructions.draw()
    win.flip()
    # Clock reset
    time_resp_clock = core.Clock()
    kb.clearEvents() 

    # Recolectar la respuesta del participante
    key, rt = event.waitKeys(keyList=['1', '2', '3', '4', '5', '6'], timeStamped=time_resp_clock)[0]
    exp.addData('probe_key', key)
    exp.addData('probe_rt', rt)
    options = ['on-task', 'about-task', 'distracted', 'deliberate', 'spontaneous', 'blank']
    exp.addData('probe_response', options[int(key)-1])
            
    # Proporcionar feedback basado en si la elección coincide con la 'respuesta_correcta'
    if int(key) == example['respuesta_correcta']:
        feedback_text = "¡Correcto!"
        exp.addData('correct', 1)
        feedback = visual.TextStim(win=win,
                            height = ExperimentParameters.text_height,
                            units = 'cm',
                            pos=(0, 1),
                            text= feedback_text,
                            wrapWidth=30,
                            color = 'green'
                            )
        
    else:
        feedback_text = "Incorrecto. La respuesta correcta era: {}".format(example['respuesta_correcta'])
        exp.addData('correct', 0)
        feedback = visual.TextStim(win=win,
                                    height = ExperimentParameters.text_height,
                                    units = 'cm',
                                    pos=(0, 1),
                                    text= feedback_text,
                                    wrapWidth=30,
                                    color = 'red'
                                    )
        

    feedback.draw()
    advance_text = visual.TextStim(win=win,
                                        height = ExperimentParameters.text_height,
                                        units = 'cm',
                                        pos=(0, -3),
                                        text= "Cuando estes listo para avanzar a la siguiente, aprieta la barra.",
                                        wrapWidth=30,
                                        color = ExperimentParameters.text_color
                                        )
    advance_text.draw()
    win.flip()
    event.waitKeys(keyList=['space'], timeStamped=False)
    
    
    exp.nextEntry()
    

# Finalizar la práctica
end_text = """
Has finalizado con esta práctica!

Recuerda, no existen respuestas correctas o incorrectas en estos sondeos sobre tus pensamientos. Lo más importante es tu honestidad y precisión al describir tu experiencia. Esto nos ayuda a entender cómo la mente navega entre diferentes estados durante tareas específicas.

Aprieta la barra para finalizar.
"""
#create text for instructions
instruction_end = visual.TextBox2(win=win,
                                    # height = 0.6,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= end_text,
                                    size = (35, None),
                                    alignment = 'center',
                                    # wrapWidth=30, 
                                    color = ExperimentParameters.text_color, 
                                    )
instruction_end.draw()      
win.flip()      
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)

total_time = experiment_clock.getTime()
exp.addData('total_experiment_duration', total_time)

win.close()
core.quit()