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
# sys.path.insert(0, '../')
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

exp_name = 'resting'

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

#create text for instructions
instruction_begin_1 = visual.TextStim(win=win,
                                    height = ExperimentParameters.text_height,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= """
Ahora haremos una tarea de descanso de 5 minutos. \n
En este momento debes permanecer 5 minutos con los ojos cerrados y sin tensar los músculos
Al finalizar de este período se te pedirá que comentes en que estuviste pensando.""",
                                    wrapWidth=30, 
                                    color = ExperimentParameters.text_color
                                    )
instruction_begin_1.draw()      
win.flip()      
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)

win.flip()

outlet.push_sample(['start'])
print('start')

core.wait(300)

outlet.push_sample(['stop'])

print('stop')
###########################
####    Probe: Open    ####
###########################
pup_sound = sound.Sound('A', secs=1, octave=5, stereo=False)
pup_sound.play()

print('open report')
audio_filename = os.path.join(subject_audios_folder, f"sub-{info_dict['ID']}_ses_{info_dict['Sesion']}_task-{exp_name}.wav")
ExpHelpers.open_report(win, exp, audio_filename, outlet, max_dur = 180)

s.sendall(b"stop\n")

print('stopping recording')

#create text for instructions
instruction_begin_1 = visual.TextStim(win=win,
                                    height = ExperimentParameters.text_height,
                                    units = 'cm',
                                    pos=(0, 0),
                                    text= """
Has finalizado. Llama al experimentador. \n
Aprieta la barra para finalizar.""",
                                    wrapWidth=30, 
                                    color = ExperimentParameters.text_color
                                    )
instruction_begin_1.draw()      
win.flip()      
#wait until space is pressed
event.waitKeys(keyList=['space'], timeStamped=False)

core.wait(5)

win.close()

print('quitting...')

core.quit()




