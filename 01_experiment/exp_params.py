class ExperimentParameters:
    def __init__(self):

        ##########################################################################
        ########                        SETTINGS                          ########
        ##########################################################################
        # self.results_folder='./results'
        # run in windows and psychopy standalon
        self.results_folder=r'C:\Users\cocud\Documents\wandering-mind\results'


        ##########################################################################
        ########                     Screen PARAMS                        ########
        ##########################################################################

        self.display_size= (1920, 1080)  # (1920 1080) # in pixels
        # self.display_size= (1920, 1080) # in pixels
        self.window_units = 'cm'
        self.background_color = '#282828'
        
        screen_width_cm = 34.5  # Example: width of your screen in cm
        screen_width_px = 1920  # Example: width of your screen in pixels
        px_per_cm = screen_width_px / screen_width_cm

        self.fullscreen=True
        if self.fullscreen==False:
            self.allowGUI = True
        else:
            self.allowGUI = False




        ##########################################################################
        ########                   EXERIMENTAL PARAMS                     ########
        ##########################################################################
        self.text_height=1
        
        self.text_color = '#F8F8F8'
        
        self.kanizsa_color = '#888888'
        
        
        
        ##########################################################################
        ########                       SART PARAMS                        ########
        ##########################################################################        
        self.stim_height = 4

        # self.fixation_time=1

        self.vis_stim_time= 0.3

        self.iti_range = (1.5, 2)

        self.stims = [1,2,3,4,5,6,7,8,9]

        self.len_segments = [2,2,3,3,3,4,4,5,] # number of repetitions

        self.n_blocks = 2
