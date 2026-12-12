#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Em-Fl & Nicobruno

Narrative during placebo-methilphenidate

Stimuli: 27: Un día cualquiera - Hebe Uhart por Mónica Cabrera - Audioteca por Lucrecia Martel y Graciela Speranza

15 trials of  1 min length trials
trigger onset - sound onset
trigger offset - sound offset
trigger number = trial number

-IMPORTANT-
audiolib 'PTB' should be used to guarantee minumum audio delay between trigger
 and audio presentation, with audioLatencyMode = 3 '
"""
# -*- coding: utf-8 -*-

import os
from os import chdir
from os.path import join
import glob

from psychopy.preferences import prefs
from psychopy.hardware import keyboard

from psychopy import logging

# import psychtoolbox as ptb
from psychtoolbox import audio
prefs.hardware['audioLib'] = ['PTB']
prefs.hardware['audioLatencyMode'] = 3 

from psychopy import core, visual,data, event, gui, sound
# from psychopy import microphone
#from psychopy.sound.microphone import Microphone


#for eye-tracker control
from psychopy.iohub import launchHubServer

#for lsl control
from pylsl import StreamInfo, StreamOutlet
import socket


import sys
# sys.path.insert(0, './Experiments')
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
    'Sesion': ['A', 'B'],
}

# Order of forms
order = ['ID', 'Sesion']

exp_name = 'narrative'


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
physio_folder = os.path.join(session_folder,"physio")
os.makedirs(physio_folder, exist_ok=True)
behavioral_folder = os.path.join(session_folder,"beh")
os.makedirs(behavioral_folder, exist_ok=True)
subject_audios_folder =  os.path.join(behavioral_folder, 'audios')
os.makedirs(subject_audios_folder, exist_ok=True)

# Name of .csv file to save the data
beh_file_name = f"sub-{info_dict['ID']}_ses-{info_dict['Sesion']}_task-{exp_name}_beh"
physio_file_name = f"sub-{info_dict['ID']}_ses-{info_dict['Sesion']}_task-{exp_name}_physio"


##########################################################################
# Initialize LSL recording
##########################################################################
# Construct the command to send to LSL App Recorder
# Note: You might need to adjust the path to match your exact folder structure
modality = 'physio'
command = f"filename {{root:C:/Users/cocud/Documents/wandering-mind/results/}} {{template:sub-%p/ses-%s/physio/{physio_file_name}.xdf}}  {{participant:{info_dict['ID']}}} {{session:{info_dict['Sesion']}}} {{task:{exp_name}}} {{modality: {modality}}}\n"
# Send commands to LSL App Recorder
s = socket.create_connection(("localhost", 22345))
s.sendall(b"update\n")
s.sendall(b"select all\n")
s.sendall(command.encode())  # Convert the command string to bytes
s.sendall(b"start\n")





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
win =visual.Window(
                size=ExperimentParameters.display_size,
                monitor='testMonitor',
                winType='pyglet',
                useFBO=True,
                units= ExperimentParameters.window_units,
                fullscr=ExperimentParameters.fullscreen,
                allowGUI= ExperimentParameters.allowGUI,
                screen=1,
                color= ExperimentParameters.background_color
                )

info_dict['frame_rate'] = win.getActualFrameRate()
experiment_clock = core.Clock()

####################################################
# Initialize the microphone
#mic = Microphone(streamBufferSecs = 60.0)  # open the microphone
# Initialize the microphone
# microphone.switchOn(sampleRate=24000)

# setting keyboard
kb = keyboard.Keyboard()
# set q for quit
# event.globalKeys.add(key='escape', func=core.quit)

# ---> Define general path
exp_path = os.path.dirname(os.path.realpath(__file__))

# ---> Path for instructions
path_task_instructions = join(exp_path,'instructions/') # for linux
# path_task_instructions = join(exp_path,'instructions\\') # for windows

# ---> Path for audio files
path_audios = join(exp_path,'audio_stims/') # linux
# path_audios = join(exp_path,'aud_data\\') #windows

# ---> set volume
volumen_stimuli = 0.9

# ---> List audio files
chdir(path_audios)
audioS =  glob.glob(("*.wav"))
audioS.sort()

print(audioS)

#Pretty slides
instructions_1 = visual.ImageStim(win=win, units='pix',image= path_task_instructions +'inst_1.png')
instructions_2 = visual.ImageStim(win=win, units='pix',image= path_task_instructions +'inst_2.png')
instructions_3 = visual.ImageStim(win=win, units='pix',image= path_task_instructions +'inst_3.png')
instructions_4 = visual.ImageStim(win=win, units='pix',image= path_task_instructions +'inst_4.png')
end_slide = visual.ImageStim(win=win, units='pix',image= path_task_instructions +'end.png')



ExpHelpers.karolinska_sleepiness_scale(win, exp)
ExpHelpers.drug_effects_question(win, exp)
exp.nextEntry()          


# -------------- ROUTINE STARTS ----------------- #

print ('Experiment GO')
trialClock = core.Clock()

for trigCode,stim in enumerate(audioS):  
    trigCode = trigCode + 1 # counter for trial and trigger code
    exp.addData('segment', trigCode - 1)

        
    #If first trial show instructions 
    if trigCode == 1:
        instructions_1.draw()
        win.flip()
        event.waitKeys()
        instructions_2.draw()
        win.flip()
        event.waitKeys()
        instructions_3.draw()
        win.flip()
        event.waitKeys()
        instructions_4.draw()
        win.flip()
        event.waitKeys()
        ExpHelpers.draw_kanizsa_figure(win)
        win.flip()
        core.wait(0.5)
        
       
    print ('audio file: '+  stim+ '\n'+'TRIGCODE:'+' '+ str(trigCode))
       
    audio_stimuli = sound.Sound(value = path_audios + stim)
    audio_stimuli.setVolume(volumen_stimuli)

    # port.setData(trigCode)  # TRIGGER ON beginning of sound
    outlet.push_sample([f'{trigCode}'])
    audio_stimuli.play()
    startTime = core.getTime() 
    duration = audio_stimuli.getDuration()
    
    core.wait(duration)
    
    outlet.push_sample(['OFF_SOUND'])
    # port.setData(0)  # TRIGGER OFF end of sound
    
    ###########################
    ####   Thought Probes  ####
    ###########################

    ExpHelpers.thought_probes(win, exp, outlet, kb, task = 'narrative')
    
    ###########################
    ####    Probe: Open    ####
    ###########################
    audio_filename = os.path.join(subject_audios_folder, f"sub-{info_dict['ID']}_ses_{info_dict['Sesion']}_task-{exp_name}_probe-{trigCode -1}.wav")
    ExpHelpers.open_report(win, exp, audio_filename, outlet)


    # endExpNow = False  # flag for 'escape' or other condition => quit the exp
    # theseKeys = event.getKeys()
    # if "escape" in theseKeys:
    #     endExpNow = True
    #         # check for quit (the Esc key)
    # if endExpNow or event.getKeys(keyList=["escape"]):
    #     core.quit()
    
    ExpHelpers.draw_kanizsa_figure(win)
    win.flip()
    exp.nextEntry()          
            
end_slide.draw()
win.flip()

total_time = experiment_clock.getTime()
exp.addData('total_experiment_duration', total_time)
print(total_time)

s.sendall(b"stop\n")

core.wait(5)

win.close()

print('quitting...')

core.quit()
