# Experimental Design and Procedure
The study employs a within-subject, double-blind design, comparing the effects of methylphenidate to a placebo across two sessions. One week prior to the experimental sessions, baseline scales are distributed to participants to ensure they have sufficient time to complete them, thereby minimizing the burden on the day of the experiment.

During each session, participants consume the substance—either methylphenidate or placebo—contained in a pre-assigned, double-blind envelope. This is followed by a one-hour waiting period to allow for absorption and onset of effects. During this interval, participants complete pre-experimental scales and proceed to set up the devices necessary for data collection, including EEG, peripheral measurement devices, and eye-tracking equipment.

In Session 'A' only, participants engage in a [probe training task](./probe_training_task.py). This involves a comprehensive explanation of each probe and its options, followed by twelve practice examples (two per ‘Where probe’ category). These examples help participants understand potential thought processes during the experiment. After each response, participants receive feedback on their answers, and any lingering uncertainties are clarified by the experimenter.

Following the waiting period, participants perform the first [Sustained Attention to Response Task (SART)](./SART/). The order of the Visual and Auditory SARTs is counterbalanced among participants and consistent across the two sessions for each individual. After completing the first SART, which lasts about 30 minutes, participants performs a [resting state task](./resting_state.py) with their eyes closed for 5 minutes. At this moment, participants tell the experimenter if they believed that they ingested a placebo or a methylphenidate capsule. The [Narrative Listening Task (NLT)](Narrative_task/) then follows for another 30 minutes, during which participants are instructed to fixate on the screen, though the chinrest is not used. After a brief rest post-NLT, the second SART is conducted. After completing all tasks, participants fill out post-experiment scales before departing.

Each session lasts approximately three hours, with one hour allocated to substance absorption and setup, and two hours dedicated to the completion of the four tasks, including 5-minute breaks between tasks.

## Methylphenidate Dosage
The dosing procedure adheres to a double-blind protocol, ensuring neither the participant nor the day's researcher knows whether methylphenidate or placebo is being administered. A separate researcher, not involved in data collection, prepares the dosage protocol and encapsulates the medication in opaque gelatin capsules to obscure the contents. This researcher also maintains detailed records of the doses administered during each session for later analysis.

Immediate-release methylphenidate hydrochloride tablets (20 mg, Rubifen®, Laboratorios Bagó, Buenos Aires, Argentina) are used, encapsulated alongside identical placebo capsules containing sugar pills. The chosen dose for this study is 20 mg, which is within the safe and effective range typically prescribed (20-30 mg/day), ensuring a significant impact on the participants while maintaining safety.


## Thought Probes
Throughout the tasks, participants will be asked to report on their attention state using thought probes (Probe-Caught - PC). The PC probes will interrupt the task intermittently and pseudo-randomly at intervals. When interrupted, four questions will be posed to participants.


The first will assess their thoughts and intentionality: "Where were your thoughts just now?" asking them to classify their current thoughts before the interruption according to six categories:
1. On-task (focused attention)
2. Task-related thoughts
3. Distraction (internal or external interference to stimuli)
4. Deliberate thoughts unrelated to the task
5. Spontaneous thoughts unrelated to the task
6. Mind-Blanking

Before the start of the experiment, participants will receive training in the correct categorization of TUTs ([Probe Training Task](probe_training_task.py)), including different examples for each category and a questionnaire to assess their understanding.

After answering that question, they will be asked about the reliability of their report: "How sure/confident are you about the report you just gave?":
1. Not at all confident
2. Somewhat confident
3. Quite confident
4. Extremely confident

Subsequently, participants will be asked to quantify the depth of their immersion in those thoughts: "How immersed were you?":
1. Very little immersed in [`Report`]
2. Immersed in [`Report`]
3. Quite immersed in [`Report`]
4. Very immersed in [`Report`]

Finally, they will be asked to describe the content of their thoughts freely. For this, the experiment will allow audio recording so that participants can express themselves freely in response to the question "Could you describe in your own words your mental state before the interruption?". Participants will be encouraged to express if they do not remember the content of their thoughts in that way and to continue without having to make the report if they are uncomfortable. Participants will have a maximum of one minute to respond.

![probes](Figs/Probes.png)
***Fig 2.* This figure illustrates the sequence of thought probes used to assess the mental state of participants during the SART. Participants are asked to identify where their mind was just before the interruption, assess their confidence in the accuracy of their report, evaluate their level of immersion in the reported mental state, and describe their mental state in their own words via a voice recording. Each probe is designed to capture different dimensions of cognitive awareness and meta-cognitive evaluation, aiding in understanding participants' attentional focus and thought processes during the different tasks.**