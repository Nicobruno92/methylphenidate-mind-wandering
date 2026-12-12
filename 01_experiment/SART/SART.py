# SART
# Author: Nicolas Bruno

import random 
import os
import time
import numpy as np

from psychopy.preferences import prefs
from psychopy.hardware import keyboard

import psychtoolbox as ptb
from psychtoolbox import audio
prefs.hardware['audioLib'] = ['PTB']
prefs.hardware['audioLatencyMode'] = 3 

from psychopy import logging

from psychopy import core, visual,data, event, gui, sound, monitors
from psychopy.tools.monitorunittools import pix2cm
# from psychopy import microphone
#from psychopy.sound.microphone import Microphone


#for eye-tracker control
from psychopy.iohub import launchHubServer

#for lsl control
from pylsl import StreamInfo, StreamOutlet
import socket


import sys
#sys.path.insert(0, './Experiments')
sys.path.insert(0, '../')
from exp_params import ExperimentParameters
from exp_helpers import ExpHelpers
from exp_instructions import ExperimentInstructions
ExperimentParameters = ExperimentParameters()
ExpHelpers = ExpHelpers
ExperimentInstructions = ExperimentInstructions()


########################################################################
# Set up LabStreamingLayer stream.
info = StreamInfo(name='markers', type='Markers', channel_count=1,
                     channel_format='string', source_id='sart-markers')
outlet = StreamOutlet(info)  # Broadcast the stream.

# This is not necessary but can be useful to keep track of markers and the
# events they correspond to.

# Send triggers to test communication.
for _ in range(5):
    outlet.push_sample(['test'])
    core.wait(0.5)

########################################################################
# GUI for subject information

# Form
info_dict = {
    'ID': 'XX',
    'Sesion': ['','A', 'B'],
    'Tarea': ['','visual', 'auditiva'],
    'Práctica': ['Sí', 'No']
}

# Order of forms
order = ['ID', 'Sesion', 'Tarea']

### UNCOMMENT THIS TO USE THE FORMS. It's commented for coding practicity.###
# Instantiate dialog box
my_dlg = gui.DlgFromDict(info_dict, title= 'SART',
                            order=order)
if my_dlg.OK == False:
    core.quit()  # user pressed cancel

info_dict['date'] = data.getDateStr()
exp_name = f"SART_{info_dict['Tarea']}"

if info_dict['Tarea'] == 'auditiva':
    exp_name = 'sartauditiva'
else:
    exp_name = 'sartvisual'

info_dict['exp_name'] = exp_name
info_dict['Sesion'] = info_dict['Sesion'].lower()

##########################################################################
# Experiment data settings
##########################################################################
#audio_stims_folder = r'\Experiments\SART\audio_stims'
audio_stims_folder = r'.\audio_stims'
audios = {str(num): sound.Sound(os.path.join(audio_stims_folder, f"{num}.wav")) for num in range(1, 10)}


# create folder to save experiment data for each subject in BIDS format
subject_folder = os.path.join(ExperimentParameters.results_folder, f"sub-{info_dict['ID']}")
os.makedirs(subject_folder, exist_ok=True)
session_folder = os.path.join(subject_folder,f"ses-{info_dict['Sesion']}")
os.makedirs(session_folder, exist_ok=True)
physio_folder = os.path.join(session_folder,"physio")
os.makedirs(physio_folder, exist_ok=True)
behavioral_folder = os.path.join(session_folder,"beh")
os.makedirs(behavioral_folder, exist_ok=True)
subject_audios_folder =  os.path.join(behavioral_folder, 'audios')
os.makedirs(subject_audios_folder, exist_ok=True)

# Name of .csv file to save the data
beh_file_name = f"sub-{info_dict['ID']}_ses-{info_dict['Sesion']}_task-{exp_name}_beh"
physio_file_name = f"sub-{info_dict['ID']}_ses-{info_dict['Sesion']}_task-{exp_name}_physio"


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
monitor = monitors.Monitor(name='BENQ', width=62.5,distance = 60)  # Replace with your monitor width in cm
monitor.setSizePix((1920, 1080))  # Replace with your monitor resolution

win = visual.Window(
                size=ExperimentParameters.display_size,
                monitor= monitor,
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


##########################################################################
# Initialize LSL recording
##########################################################################
# Construct the command to send to LSL App Recorder
# Note: You might need to adjust the path to match your exact folder structure
modality = 'physio'
command = f"filename {{root:C:/Users/cocud/Documents/wandering-mind/results/}} {{template:sub-%p/ses-%s/{modality}/{physio_file_name}.xdf}}  {{participant:{info_dict['ID']}}} {{session:{info_dict['Sesion']}}} {{task:{exp_name}}} {{modality: {modality}}}\n"
# Send commands to LSL App Recorder
s = socket.create_connection(("localhost", 22345))
s.sendall(b"update\n")
s.sendall(b"select all\n")
s.sendall(command.encode())  # Convert the command string to bytes
s.sendall(b"start\n")

    
##########################################################################
#Eye tracker configuration
iohub_config = {
            'eyetracker.hw.gazepoint.gp3.EyeTracker':
            {'name': 'tracker', 'device_timer': {'interval': 0.005}, 
            # 'save_events': False, 'stream_events':False, 
            # 'color_type': 'hex',
            # 'screen_background_color': ExperimentParameters.background_color,
            # 'text_color': ExperimentParameters.text_color,
        }}
    
io = launchHubServer(**iohub_config)
# Connect to eye tracker
tracker = io.devices.tracker

####################################################
# Initialize the microphone
#mic = Microphone(streamBufferSecs = 60.0)  # open the microphone
# Initialize the microphone
# microphone.switchOn(sampleRate=48000)

#setting keyboard
kb = keyboard.Keyboard()
#set q for quit
event.globalKeys.add(key='q', func=core.quit)

########################################################################
################        Experiment Started        ######################
########################################################################

#create text for instructions
instruction_begin_1 = visual.TextStim(win=win,
                                    height = ExperimentParameters.text_height,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= ExperimentInstructions.initial_text_1,
                                    wrapWidth=30, 
                                    color = ExperimentParameters.text_color
                                    )
instruction_begin_1.draw()      
win.flip()      
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)

instruction_begin_2 = visual.TextStim(win=win,
                                    height = ExperimentParameters.text_height,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= ExperimentInstructions.initial_text_2,
                                    wrapWidth=30, 
                                    color = ExperimentParameters.text_color
                                    )
instruction_begin_2.draw()      
win.flip()     
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)     


if info_dict['Práctica'] == 'Sí':
    ################################################################################
    ############################## Practice Segment ################################
    ################################################################################
    result = ExpHelpers.generate_trials(ExperimentParameters.stims, len(ExperimentParameters.stims) * 2, exclude_three_in_last_n=5)
    # Create list of trial dictionaries
    trial_list = [{'stim': stim, 'condition': 'go' if stim != 3 else 'nogo'} for stim in result]
    # Create TrialHandler object
    trials = data.TrialHandler(trial_list, nReps=1, method='sequential') #its already pseudorandomized
    for trial in trials:
        # Check for quit (the Esc key)    
        # if event.getKeys('q'):
        #     win.close()
        #     core.quit()
        ###############
        #### Trial ####
        ###############

        ################### Stimuli Period ###################
        # Draw kanizsa figure for fixation both visual and auditory
        ExpHelpers.draw_kanizsa_figure(win)

        # if Visual Task
        if info_dict['Tarea'] == 'visual':
            # visual stimulus retrieving
            stim = visual.TextStim(win=win,
                    text=trial['stim'], 
                    height= ExperimentParameters.stim_height, 
                    color = ExperimentParameters.text_color,
                    pos=(0,0))
            stim.draw()
            
            # Add the white square for photodiode trigger
            square_size = 2.5  # size in cm
            square = visual.Rect(win=win,
                                width=square_size,  # convert cm to pixels
                                height=square_size ,  # convert cm to pixels
                                fillColor='white',
                                pos=(pix2cm(win.size[0]/2, monitor)-square_size/2, -pix2cm(win.size[1]/2, monitor)+square_size/2),  # top right corner
                                # pos = (10, 10),
                                units='cm')  # ensure the units are in cm

            # Draw the stimulus and the square
            square.draw()
            
            # Flush the buffers
            event.clearEvents()
            # Clock reset
            time_resp_clock = core.Clock()  
            time_resp_clock.reset()
            
            win.flip()     
            core.wait(ExperimentParameters.vis_stim_time)
            
            # Add the white square for photodiode trigger
            # square_size = 2.8  # size in cm
            # square_black = visual.Rect(win=win,
            #                     width=square_size,  # convert cm to pixels
            #                     height=square_size,  # convert cm to pixels
            #                     fillColor='black',
            #                     pos=(pix2cm(win.size[0]/2, monitor)-square_size/2, -pix2cm(win.size[1]/2, monitor)+square_size/2),  # top right corner
            #                     # pos = (10, 10),
            #                     units='cm')  # ensure the units are in cm

            # # Draw the stimulus and the square
            # square_black.draw()
            
            
        # if Auditory Task
        if info_dict['Tarea'] == 'auditiva':
            # Play the auditory stimulus based on the 'stim' value of the current trial
            stim_audio = audios[str(trial['stim'])]  # Retrieve the corresponding Sound object

            if trial['condition'] == 'nogo':
                def play_audio():
                    stim_audio.play()  # Play the sound
                    
                win.callOnFlip(play_audio)
            else:
                def play_audio():
                    stim_audio.play()  # Play the sound
                    
                win.callOnFlip(play_audio)
            # Flush the buffers
            event.clearEvents()
            # Clock reset
            time_resp_clock = core.Clock()
            time_resp_clock.reset()

            win.flip()
            
            core.wait(stim_audio.getDuration())  # Wait for the sound to finish playing
        
        ################### Fixation and Response Period ###################
        response = event.getKeys(keyList=['space'], timeStamped=time_resp_clock)
        
        # # Draw fixation
        ExpHelpers.draw_kanizsa_figure(win)
        win.flip()          
        core.wait(ExpHelpers.random_iti(ExperimentParameters.iti_range)) 
        
    ###########################
    ####   Thought Probes  ####
    ###########################
    ExpHelpers.thought_probes(win, exp, outlet, kb, task = "SART", practice=True)


    open_instructions = visual.TextStim(win=win,
                                        height=ExperimentParameters.text_height,
                                        units='cm',
                                        pos=(0, 0),
                                        text=ExperimentInstructions.openreport_text,
                                        wrapWidth=30,
                                        color=ExperimentParameters.text_color)
    open_instructions.draw()
    win.flip()

    # Wait until 'return' is pressed
    event.waitKeys(keyList=['space'])
    time_resp_clock = core.Clock()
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
    key, rt = event.waitKeys(keyList=['return'], timeStamped=time_resp_clock)[0]
    win.flip()


################################################################################
############################## Experiment Blocks ###############################
################################################################################
probe_n = 0

for block in range(ExperimentParameters.n_blocks):

    exp.addData('block', block)
    ExpHelpers.karolinska_sleepiness_scale(win, exp)
    ExpHelpers.drug_effects_question(win, exp)
    exp.nextEntry()
    
    ###########################
    ####### Calibration Starts ########
    instruction_calibration = visual.TextStim(win=win,
                                    height = ExperimentParameters.text_height,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= ExperimentInstructions.calibration_test,
                                    wrapWidth=30,
                                    color = ExperimentParameters.text_color
                                    )
    instruction_calibration.draw()
    win.flip()
    #wait until space is pressed
    event.waitKeys(keyList=['space'], timeStamped=False)

    win.close()  # Close window before calibration

    calibration = tracker.runSetupProcedure()  # Run calibration
    core.wait(1)
    
    calibration = tracker.runSetupProcedure()  # Run calibration twice

    while calibration == None:
        calibration = tracker.runSetupProcedure()
        core.wait(1)
    
    calibration_file = f"sub-{info_dict['ID']}_ses-{info_dict['Sesion']}_task-{exp_name}_calibration_results.txt"
    
    try:
        ExpHelpers.save_calibration_results(calibration, os.path.join(physio_folder, calibration_file))
    except:
        pass
    
    win = visual.Window(
                size=ExperimentParameters.display_size,
                monitor=monitor,
                winType='pyglet',
                useFBO=True,
                units=ExperimentParameters.window_units,
                fullscr=ExperimentParameters.fullscreen,
                allowGUI= ExperimentParameters.allowGUI,
                screen=1,
                color= ExperimentParameters.background_color
                )    
    
    instruction_start = visual.TextStim(win=win,
                                    height = ExperimentParameters.text_height,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= ExperimentInstructions.start_text,
                                    wrapWidth=30,
                                    color = ExperimentParameters.text_color
                                    )
    instruction_start.draw()      
    win.flip()     
    #wait until space is pressed
    event.waitKeys(keyList=['space'], timeStamped=False)
    
    outlet.push_sample(['BLOCK_START'])
    randomize_order = random.sample(ExperimentParameters.len_segments, len(ExperimentParameters.len_segments))
    for segment,segment_len in enumerate(randomize_order):
        # Decide whether this trial should end with a 3 or not have a 3 in the last 5 positions
        if random.choice([True, False]):
            # Ensure a "3" at the end
            result = ExpHelpers.generate_trials(ExperimentParameters.stims, len(ExperimentParameters.stims) * segment_len, end_with_three=True)
        else:
            # Exclude "3" in the last 5 positions
            result = ExpHelpers.generate_trials(ExperimentParameters.stims, len(ExperimentParameters.stims) * segment_len, exclude_three_in_last_n=5)
        print('trials generated')
        
        # Create list of trial dictionaries
        trial_list = [{'stim': stim, 'condition': 'go' if stim != 3 else 'nogo'} for stim in result]

        # Create TrialHandler object
        trials = data.TrialHandler(trial_list, nReps=1, method='sequential') #its already pseudorandomized

        exp.addLoop(trials)
        
        ################### First fixation period ###################
        # so it doesnt start the first trial with the stim directly
        # # Draw fixation
        ExpHelpers.draw_kanizsa_figure(win)
        win.callOnFlip(outlet.push_sample, x = ['fixation'])
        win.flip()
        iti = ExpHelpers.random_iti(ExperimentParameters.iti_range)
        core.wait(iti)
        
        print(f'segment {segment} started')
        # Loop through trials
        for trial in trials:
            trials.addData('block', block)
            trials.addData('segment', segment)
            trials.addData('segment_len', len(trial_list))
            trials.addData('iti', iti)
            
            
            # # Check for quit (the Esc key)    
            if event.getKeys('q'):
                win.close()
                core.quit()
            ###############
            #### Trial ####
            ###############

            ################### Stimuli Period ###################
            # Draw kanizsa figure for fixation both visual and auditory
            ExpHelpers.draw_kanizsa_figure(win)
            trials.addData('stim_dur', ExperimentParameters.vis_stim_time)
            
            print(trial['stim'])

            # if Visual Task
            if info_dict['Tarea'] == 'visual':
                stim_dur =  ExperimentParameters.vis_stim_time
                trials.addData('stim_dur', stim_dur)
                if trial['condition'] == 'nogo':
                    win.callOnFlip(outlet.push_sample, x = ['NOGO'])
                else:
                    win.callOnFlip(outlet.push_sample, x = ['GO'])
                # visual stimulus retrieving
                stim = visual.TextStim(win=win,
                        text=trial['stim'], 
                        height= ExperimentParameters.stim_height, 
                        color = ExperimentParameters.text_color,
                        pos=(0,0))
                stim.draw()
                            
                
                # Add the white square for photodiode trigger
                square_size = 2.8  # size in cm
                square = visual.Rect(win=win,
                                    width=square_size,  # convert cm to pixels
                                    height=square_size,  # convert cm to pixels
                                    fillColor='white',
                                    pos=(pix2cm(win.size[0]/2, monitor)-square_size/2, -pix2cm(win.size[1]/2, monitor)+square_size/2),  # top right corner
                                    # pos = (10, 10),
                                    units='cm')  # ensure the units are in cm

                # Draw the stimulus and the square
                square.draw()
                
                # Flush the buffers
                event.clearEvents()
                # Clock reset
                time_resp_clock = core.Clock()
                win.flip()
                
                
            # if Auditory Task
            if info_dict['Tarea'] == 'auditiva':
                # Play the auditory stimulus based on the 'stim' value of the current trial
                stim_audio = audios[str(trial['stim'])]  # Retrieve the corresponding Sound object
                stim_dur =  stim_audio.getDuration()
                trials.addData('stim_dur', stim_dur)
                

                if trial['condition'] == 'nogo':
                    def play_audio():
                        stim_audio.play()  # Play the sound
                        outlet.push_sample(['NOGO'])                        
                    
                    win.callOnFlip(play_audio)
                else:
                    def play_audio():
                        stim_audio.play()  # Play the sound
                        outlet.push_sample(['GO'])

                    win.callOnFlip(play_audio)

                event.clearEvents()
                
                time_resp_clock = core.Clock()
                # Clock reset
                win.flip()

            
            ################### Fixation and Response Period ###################
            iti = ExpHelpers.random_iti(ExperimentParameters.iti_range)
            
            flip_done = False
            response_given = False
            while (iti + stim_dur) - time_resp_clock.getTime()  > 0:
                if time_resp_clock.getTime() > stim_dur and not flip_done:
                    # # Draw fixation
                    ExpHelpers.draw_kanizsa_figure(win)
                    win.flip()
                    outlet.push_sample(['fixation'])
                    flip_done = True
                
                if not response_given:
                    response = event.getKeys(keyList=['space'], timeStamped=time_resp_clock)
                    if response:
                        outlet.push_sample(['response'])
                        response_given = True

                core.wait(0.01)

                            
            if not response:
                time_to_save = None
                thisKey = None 

            else:
                time_to_save = response[0][1]
                thisKey = response[0][0]
                # if thisKey in ['q']:
                #     s.sendall(b"stop\n")
                #     time.sleep(1)
                #     # Task shutdown
                #     win.close()
                #     core.quit() #abort experiment

                    
            print(time_to_save)
            trials.addData('RT_space', time_to_save)
            trials.addData('key_response', thisKey)

            
            exp.nextEntry()

        core.wait(1.5)
        ###########################
        ####   Thought Probes  ####
        ###########################
        exp.addData('block', block)
        exp.addData('segment', segment)
        exp.addData('probe', probe_n)
        ExpHelpers.thought_probes(win, exp, outlet, kb, task = 'SART')
        print("thought probes") 
        
        ###########################
        ####    Probe: Open    ####
        ###########################
        audio_filename = os.path.join(subject_audios_folder, f"sub-{info_dict['ID']}_ses_{info_dict['Sesion']}_task-{exp_name}_probe-{probe_n}.wav")
        ExpHelpers.open_report(win, exp, audio_filename, outlet)

        
        core.wait(1)
            
        print(f"segment {segment} finished")
        
        exp.nextEntry()
        
        probe_n += 1
        
        ########################### 
        if block == 0 and segment != len(randomize_order)-1:
            restart_instructions = visual.TextStim(win=win,
                                                height = ExperimentParameters.text_height,
                                                units = 'cm',
                                                pos=(0, 0),
                                                text= ExperimentInstructions.restart_segment_text,
                                                wrapWidth=30, 
                                                color = ExperimentParameters.text_color
                                                )
            restart_instructions.draw()      

            win.flip()
            event.waitKeys(keyList=['space'], timeStamped=False)   
            
    if block == 0:
        outlet.push_sample(['BLOCK_END'])
            
        instruction_block_end = visual.TextStim(win=win,
                                        height = ExperimentParameters.text_height,
                                        units = 'cm',
                                        pos=(0, 0),
                                        text= ExperimentInstructions.block_end_text,
                                        wrapWidth=30,
                                        color = ExperimentParameters.text_color
                                        )
        instruction_block_end.draw()      
        win.flip()     
        #wait until space is pressed
        event.waitKeys(keyList=['space'], timeStamped=False)   
        block += 1


instruction_end = visual.TextStim(win=win,
                                height = ExperimentParameters.text_height,
                                units = 'cm',
                                pos=(0, 0),
                                text= ExperimentInstructions.end_text,
                                wrapWidth=30,
                                color = ExperimentParameters.text_color
                                )
instruction_end.draw()      
win.flip()     
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)   

total_time = experiment_clock.getTime()
exp.addData('total_experiment_duration', total_time)
#stop recording
s.sendall(b"stop\n")
# rcs.stopRecording()
# rcs.mode = 'default'  # stops monitoring mode
time.sleep(5)
# Task shutdown
win.close()

print('quitting...')
core.quit()