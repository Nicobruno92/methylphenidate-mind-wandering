class ExperimentInstructions:
    def __init__(self):
        self.kss_text =  """ Por favor antes de comenzar te solicitamos que respondas la siguiente pregunta sobre tu estado de somnoliencia actual. \n\n"""
        
        self.deq_text =  """ Además le solicitamos que nos indiqué ¿Qué tan bajo los efectos de la sustancia psicoactiva se siente en este momento?"""
        
        
        #Initial SART instructions
        self.initial_text_1 =  """
        Bienvenidos a este experimento de Psicofísica. \n\n
        En esta tarea cada vez que veas/escuches un numero deberas presionar la tecla 'Barra espaciadora' de tu teclado. \n
        Excepto cuando veas/escuches el número 3, en ese caso no deberas presionar ninguna tecla. \n\n
        Para continuar aprieta la barra espaciadora."""
        
        self.initial_text_2 =  """
        De tanto en tanto durante el experimento serás interrumpido/a. \n
        Cuando esto suceda deberás responder preguntas sobre tu estado mental justo antes de la interrupción. \n\n
        Presiona la barra espaciadora para iniciar los ensayos de prueba."""
        
        self.calibration_test = """
        Ahora vamos a hacer una calibración de tu mirada.\n
        Para esto vas a ver una serie de puntos en la pantalla, \n
        los cuales vas a tener que seguir atentantamente con tu mirada
        \n\n
        Aprieta la barra espaciadora para iniciar la calibración"""
                                
        self.start_text = """
        Ahora está todo listo para comenzar con el experimento. \n\n
        \n\n
        Aprieta la barra espaciadora para iniciar el experimento"""
                            
        self.block_end_text = """
        Has terminado el primer bloque.\n
        Llama al experimentador! \n\n
        Aprieta la barra espaciadora para continuar con el siguiente bloque.
                            """
        
        self.end_text = """
        Has finalizado esta tarea.\n
        Llama al experimentador para que te diga como continuar. \n
        ¡Muchas gracias por participar!\n\n
        Aprieta la barra espaciadora para terminar."""
        
        #Probe questions
        self.probe_text =  """ 
        ¿Cuál de las siguientes opciones describe mejor en qué estabas pensando justo antes de la presentación de esta pantalla (últimos ensayos)?  \n\n
        1: En la tarea \n
        2: Pensamientos relacionados con la tarea \n
        3: Distraído/a (en estímulos externos no relacionados con la tarea) \n 
        4: Pensamientos deliberados no relacionados con la tarea \n
        5: Pensamientos involuntarios no relacionados con la tarea \n
        6: Mente en blanco \n\n
        7: Me quede dormido/a \n\n
        Responder con los números del teclado."""

        self.confidence_text = """
        ¿Qué tan seguro/confiado estás del reporte que acabas de dar sobre tu estado mental? \n\n
        1: Para nada seguro/a \n
        2: Algo seguro/a \n
        3: Bastante seguro/a \n
        4: Completamente seguro/a \n\n
        Responder con los números del teclado."""

        # Define depth_text with a placeholder
        self.depth_text_template = """
        ¿Qué tan inmerso estabas? \n\n
        1. Muy poco inmerso en {mind_report} \n
        2. Algo inmerso en {mind_report} \n
        3. Bastante inmerso en {mind_report} \n
        4. Completamente inmerso en {mind_report} \n\n
        Responder con los números del teclado."""

        # Initialize depth_text with the default placeholder value
        self.depth_text = self.depth_text_template.format(mind_report="reporte previo")


        self.openreport_text =  f"""
        ¿Podrías describir con tus palabras tu estado mental antes de la interrupción? \n\n
        \n\n
        \n\n
        Aprieta la BARRA ESPACIADORA para comenzar a grabar. """

        self.stopreport_text =  f""" \n\n
                            \n\n
        \n\n
        Aprieta ENTER para finalizar de grabar."""
    
        self.restart_segment_text = f""" 
        ¿Estás listo para comenzar nuevamente? \n\n
        Recordá que cada vez que veas/escuches un numero deberas presionar la tecla 'Barra espaciadora' de tu teclado excepto con el 3. \n
        \n\n
        \n\n
        Aprieta la BARRA ESPACIADORA para comenzar el experimento nuevamente.
        """


    def update_depth_text(self, probe_response):
        opciones = ['la tarea', 'pensamientos relacionados con la tarea', 'estímulos externos no relacionados con la tarea', 'pensamientos deliberados no relacionados con la tarea', 'pensamientos involuntarios no relacionados con la tarea', 'mente en blanco', 'dormido/a']
        # Update depth_text by replacing the placeholder with the actual response
        self.depth_text = self.depth_text_template.format(mind_report=opciones[int(probe_response)-1])