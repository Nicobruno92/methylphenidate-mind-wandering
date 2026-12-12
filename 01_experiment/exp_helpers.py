import random
import os
import numpy as np
from psychopy import sound

import sounddevice as sd
from scipy.io.wavfile import write


from exp_params import ExperimentParameters
ExperimentParameters = ExperimentParameters()
from exp_instructions import ExperimentInstructions
ExperimentInstructions = ExperimentInstructions()

from psychopy import visual, event, core


class ExpHelpers:
    # def __init__(self):
    #     self.
        
    def generate_trials(stims, trial_length, end_with_three=False, exclude_three_in_last_n=5):
        # Pre-define the trial list with None to ensure the correct length
        trial = [None] * trial_length
        
        if end_with_three:
            trial[-1] = 3  # Ensure the trial ends with a "3"
        
        if exclude_three_in_last_n > 0:
            last_n_indexes = range(trial_length - exclude_three_in_last_n, trial_length)
            if end_with_three:
                last_n_indexes = range(trial_length - exclude_three_in_last_n - 1, trial_length - 1)  # Adjust if ending with 3
            for i in last_n_indexes:
                non_three_stims = [s for s in stims if s != 3]
                trial[i] = random.choice(non_three_stims)
                stims = [s for s in stims if s != trial[i]] + [trial[i]]  # Rebalance stims to maintain randomness
        
        # #reduce amount of 3s along the segment
        # for n in range(int(trial_length//9//2)):
        #     try:
        #         stims.remove(3)
        #     except:
        #         pass
        
        # Fill the rest of the trial, avoiding immediate repeats and honoring the "3" placements
        prev_stim = None
        for i in range(trial_length):
            if trial[i] is None:
                available_stims = [s for s in stims if s != prev_stim]
                chosen_stim = random.choice(available_stims)
                if chosen_stim == 3 and random.choices([True, False], [0.4, 0.6])[0]:
                    available_stims = [s for s in stims if s != prev_stim and s != 3]
                    chosen_stim = random.choice(available_stims)

                trial[i] = chosen_stim
                prev_stim = chosen_stim
                stims = [s for s in stims if s != chosen_stim] + [chosen_stim]  # Rebalance stims

        return trial

    def draw_kanizsa_figure(win):
        shapes = []
        # Define four Pac-Man-like shapes
        for i in range(4):
            shape = visual.Pie(win=win, fillColor=ExperimentParameters.kanizsa_color, radius=0.5, colorSpace='rgb',
                            start=0 + 90 * i, end=270 + 90 * i)
            # Adjust the position for a square with clockwise rotation
            angle = np.pi / 4 * (7 - 2 * i)  # Calculate the angle for clockwise rotation
            shape.setPos([3 * np.cos(angle), 3 * np.sin(angle)])
            # Add the shape to the list
            shapes.append(shape)

        # Draw the shapes
        for shape in shapes:
            shape.draw()
            
    def random_iti(iti_range):
        return random.uniform(iti_range[0], iti_range[1])
    
    
    def karolinska_sleepiness_scale(win, exp):
        sleep_instructions = visual.TextStim(win=win,
                                    height=ExperimentParameters.text_height,
                                    units='cm',
                                    pos=(0, 3),
                                    text=ExperimentInstructions.kss_text,
                                    wrapWidth=30,
                                    color=ExperimentParameters.text_color)
        
        # Crear las opciones de la escala Likert
        opciones = ["1 = Completamente alerta", "2", "3", "4", "5", "6", "7", "8", "9 = Muy somnoliento"]
        opciones_stim = [visual.TextStim(win, text=opc, pos=(0, 0.1 - i), color= ExperimentParameters.text_color) for i, opc in enumerate(opciones)]

        # Mostrar la consigna y las opciones en pantalla
        sleep_instructions.draw()
        for opc in opciones_stim:
            opc.draw()
        win.flip()
        time_resp_clock = core.Clock()
        # Flush the buffers
        #wait until space is pressed
        key, rt = event.waitKeys(keyList= ['1', '2', '3', '4', '5', '6', '7', '8', '9'], timeStamped=time_resp_clock)[0]
        exp.addData('sleep_key', key)
        exp.addData('sleep_rt', rt)
        
    def drug_effects_question(win, exp):
        sleep_instructions = visual.TextStim(win=win,
                                    height=ExperimentParameters.text_height,
                                    units='cm',
                                    pos=(0, 3),
                                    text=ExperimentInstructions.deq_text,
                                    wrapWidth=30,
                                    color=ExperimentParameters.text_color)
        
        # Crear las opciones de la escala Likert
        opciones = ["1 = Nada", "2", "3", "4", "5", "6", "7", "8", "9 = Completamente"]
        opciones_stim = [visual.TextStim(win, text=opc, pos=(0, 0.1 - i), color= ExperimentParameters.text_color) for i, opc in enumerate(opciones)]

        # Mostrar la consigna y las opciones en pantalla
        sleep_instructions.draw()
        for opc in opciones_stim:
            opc.draw()
        win.flip()
        time_resp_clock = core.Clock()
        # Flush the buffers


        #wait until space is pressed
        key, rt = event.waitKeys(keyList= ['1', '2', '3', '4', '5', '6', '7', '8', '9'], timeStamped=time_resp_clock)[0]
        exp.addData('drug_key', key)
        exp.addData('drug_rt', rt)
        
    def thought_probes(win, exp, outlet, kb, task, practice = False):
        
            ###########################
            ####   Probe: On-task  ####
            ###########################
            #create text for instructions 
            probe_instructions = visual.TextStim(win=win,
                                                height = ExperimentParameters.text_height,
                                                units = 'cm',
                                                pos=(0, 0),
                                                text= ExperimentInstructions.probe_text,
                                                wrapWidth=30,
                                                color = ExperimentParameters.text_color
                                                )
            probe_instructions.draw()      
            
            
            if task == 'SART':
                pup_sound = sound.Sound('A', secs=0.1, octave=5, stereo=False)
                # To play the sound during your trial, simply use:
                pup_sound.play()
            
            win.callOnFlip(outlet.push_sample, x = ['content_probe'])
            win.flip()
            # Clock reset
            time_resp_clock = core.Clock()
            kb.clearEvents() 

            #wait until space is pressed
            key, rt = event.waitKeys(keyList=['1', '2', '3', '4', '5', '6', '7'], timeStamped=time_resp_clock)[0]
            if practice==False:
                outlet.push_sample(['content_probe_response'])
                exp.addData('probe_key', key)
                exp.addData('probe_rt', rt)
                options = ['on-task', 'about-task', 'distracted', 'deliberate', 'spontaneous', 'blank', 'asleep']
                exp.addData('probe_response', options[int(key)-1])
            
            

            
            ExperimentInstructions.update_depth_text(key)
            
            ###########################
            ####  Probe:Confidence ####
            ###########################
            confidence_instructions = visual.TextStim(win=win,
                                                height = ExperimentParameters.text_height,
                                                units = 'cm',
                                                pos=(0, 0),
                                                text= ExperimentInstructions.confidence_text,
                                                wrapWidth=30, 
                                                color = ExperimentParameters.text_color
                                                )
            confidence_instructions.draw()      
            
            win.callOnFlip(outlet.push_sample, x = ['confidence_probe'])
            win.flip()
            # Clock reset
            time_resp_clock = core.Clock()
            # Flush the buffers
            kb.clearEvents() 

            #wait until space is pressed
            key, rt = event.waitKeys(keyList=['1', '2', '3', '4',], timeStamped=time_resp_clock)[0]
            if practice==False:
                outlet.push_sample(['confidence_probe_response'])
                exp.addData('confidence_key', key)
                exp.addData('confidence_rt', rt)
                options = ['a little confident', 'somewhat confident',  'very confident', 'completely confident']
                exp.addData('confidence_response', options[int(key)-1])
        

            
            ###########################
            ####    Probe: Depth   ####
            ###########################

            
            depth_instructions = visual.TextStim(win=win,
                                                height = ExperimentParameters.text_height,
                                                units = 'cm',
                                                pos=(0, 0),
                                                text= ExperimentInstructions.depth_text,
                                                wrapWidth=30, 
                                                color = ExperimentParameters.text_color
                                                )
            depth_instructions.draw()      
            win.callOnFlip(outlet.push_sample, x = ['depth_probe'])
            
            win.flip()
            # Clock reset
            time_resp_clock = core.Clock()
            # Flush the buffers
            kb.clearEvents() 

            #wait until space is pressed
            key, rt = event.waitKeys(keyList=['1', '2', '3','4'], timeStamped=time_resp_clock)[0]
            if practice==False:
                exp.addData('depth_key', key)
                exp.addData('depth_rt', rt)
                options = ['a little immersed', 'somewhat immersed', 'very immersed' ,'completely immersed']
                exp.addData('depth_response', options[int(key)-1])
                outlet.push_sample(['depth_probe_response'])
            
        
    def open_report(win, exp, filename, outlet, max_dur = 60):
        
        open_instructions = visual.TextStim(win=win,
                                    height=ExperimentParameters.text_height,
                                    units='cm',
                                    pos=(0, 0),
                                    text=ExperimentInstructions.openreport_text,
                                    wrapWidth=30,
                                    color=ExperimentParameters.text_color)
        open_instructions.draw()
        win.flip()

        # Start recording
        # mic = microphone.AdvAudioCapture(                    
        #             filename=os.path.join(subject_audios_folder, f"sub-{info_dict['ID']}_ses_{info_dict['Sesion']}_task-{exp_name}_probe-{probe_n}.wav"), 
        #             )
        
        
        # Wait until ' space ' is pressed
        event.waitKeys(keyList=['space'])
        time_resp_clock = core.Clock()
        # mic.record(70,block=False)  # Adjust the duratio  n as needed
        
        samplerate=44100
        channels=2
        recording = sd.rec(int(samplerate * max_dur), samplerate=samplerate, channels=channels, dtype='float64', blocking=False)
        outlet.push_sample(['start_recording_report'])

        
        # Flush the buffers
        event.clearEvents()

        # Display stop instructions and wait for response
        stop_instructions = visual.TextStim(win=win,
                                            height=ExperimentParameters.text_height,
                                            units='cm',
                                            pos=(0, 0),
                                            text=ExperimentInstructions.stopreport_text,
                                            wrapWidth=30,
                                            color=ExperimentParameters.text_color)
        stop_instructions.draw()
        win.flip()

        # Wait until 'return' is pressed
        response = event.waitKeys(maxWait = max_dur, keyList=['return'], timeStamped=time_resp_clock)
        outlet.push_sample(['stop_recording_report'])
        if not response:
            recording_dur = max_dur
        else:
            recording_dur = response[0][1]
        exp.addData('recording_dur', recording_dur)
        win.flip()

        # Stop the recording
        # mic.stop()
        # mic.reset()
        
        # Calculate the actual number of samples recorded based on the recording time
        try:
            actual_samples_recorded = int((recording_dur + 1) * samplerate)
        except:
            actual_samples_recorded = int((max_dur + 1) * samplerate)
        
        # Trim the recording to the actual size and save
        trimmed_recording = recording[:actual_samples_recorded]
        write(filename, samplerate, np.int16(trimmed_recording * 32767))
            
    def save_calibration_results(calibration_results, filename="calibration_results.txt"):
        with open(filename, 'w') as file:
            # Iterate through the main dictionary
            for key, value in calibration_results.items():
                if isinstance(value, dict):
                    # Handle nested dictionaries, like 'SUMMARY'
                    file.write(f"{key}:\n")
                    for sub_key, sub_value in value.items():
                        file.write(f"  {sub_key}: {sub_value}\n")
                else:
                    # Write the main dictionary values
                    file.write(f"{key}: {value}\n")