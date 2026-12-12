================================================================================
ANNOTATION HARMONIZATION - MAINTENANCE DOCUMENTATION
================================================================================

This document describes the annotation harmonization system for the Wandering Mind
EEG study. The goal is to standardize event annotations so that preprocessing and
marker analysis scripts work consistently across all subjects.

================================================================================
1. INPUT FORMAT (Original Annotations)
================================================================================

Trial annotations come in this format:
  go/correct/segment-0/10,8/on-task/very confident/a little immersed
  nogo/incorrect/segment-14/31,5/spontaneous/very confident/very immersed

Where:
  - go/nogo: Trial type
  - correct/incorrect: Response accuracy
  - segment-N: Probe number (N = 0 to 15 typically)
  - X,Y: Trial counts where X = trial number in segment, Y = distance to probe
  - content: Thought probe response (on-task, spontaneous, deliberate, etc.)
  - confidence: Confidence level (very confident, somewhat confident, etc.)
  - depth: Immersion level (very immersed, somewhat immersed, etc.)

Probe events:
  - depth_probe, confidence_probe, content_probe
  - depth_probe_response, confidence_probe_response, content_probe_response

================================================================================
2. OUTPUT FORMAT (Harmonized Annotations)
================================================================================

Trial annotations are harmonized to:
  go/correct/probe-N/trial-M/distance-D/ONTASK/content/confidence/depth/confidenceX/depthY

Where:
  - go/nogo: Trial type (preserved)
  - correct/incorrect: Response accuracy (preserved)
  - probe-N: Probe number (standardized prefix, backward-aligned to the NEXT probe)
  - trial-M: Trial number within segment (standardized prefix)
  - distance-D: Distance to probe end (standardized prefix, ends at 0)
  - ONTASK/OFFTASK: Binary classification based on content
  - content: Original thought probe response (preserved)
  - confidence: Original confidence level (preserved)
  - depth: Original immersion level (preserved)
  - confidenceX: Numeric Likert scale value (1-5)
  - depthY: Numeric depth scale value (1-4)

Thought probe events are harmonized to:
  THOUGHT_PROBE/probe-N/ONTASK/content/confidence/depth/confidenceX/depthY

================================================================================
3. ONTASK/OFFTASK CLASSIFICATION
================================================================================

Configured in config.yaml under annotation_harmonization.ontask_labels

Default:
  ONTASK = "on-task"
  OFFTASK = everything else (spontaneous, deliberate, blank, distracted, asleep, etc.)

================================================================================
4. NUMERIC TRANSFORMATIONS (Likert Scales)
================================================================================

The harmonization process adds numeric suffixes based on the text responses:

Confidence (1-5):
  - "not at all": 1
  - "a little": 2
  - "moderately": 3
  - "fairly": 4
  - "completely": 5

Depth/Immersion (1-4):
  - "not at all": 1
  - "a little": 2
  - "moderately": 3
  - "very": 4

================================================================================
5. TEMPORAL ALIGNMENT (Retroactive Labeling)
================================================================================

Trials are assigned the probe-N ID and response data of the FIRST content_probe
event that follows them in time. This ensures that even if a baseline probe
exists at the start of the recording (probe-0), task trials correctly reference
the probe that asked about them (e.g., probe-1).

================================================================================
6. BAD_REST ANNOTATIONS
================================================================================

The pipeline automatically generates "BAD_rest" annotations during the period 
when a subject is answering a probe. This interval starts at the THOUGHT_PROBE 
onset and ends at the first "fixation" (start of the next block).

================================================================================
7. THOUGHT PROBE CONTENT CATEGORIES
================================================================================

Possible values for the content dimension:
  - on-task: Focused on the task
  - about task: Thinking about task but not focused
  - distracted: External distraction
  - spontaneous: Spontaneous mind-wandering
  - deliberate: Deliberate mind-wandering
  - blank: Mind blank
  - asleep: Drowsy/asleep

================================================================================
5. CONFIDENCE LEVELS (Likert Scale)
================================================================================

  - completely confident
  - very confident
  - somewhat confident
  - a little confident
  - not at all confident

================================================================================
6. DEPTH/IMMERSION LEVELS (Likert Scale)
================================================================================

  - very immersed
  - somewhat immersed
  - a little immersed
  - not at all immersed

================================================================================
7. FILES INVOLVED
================================================================================

config.yaml
  - annotation_harmonization.enabled: Enable/disable harmonization
  - annotation_harmonization.ontask_labels: Labels classified as ONTASK

utils/marker_correction.py
  - parse_trial_annotation(): Parses original annotation format
  - harmonize_trial_annotation(): Creates harmonized trial annotation
  - harmonize_probe_annotation(): Creates harmonized probe annotation
  - harmonize_annotations(): Main function to harmonize all annotations

data_harmonization.py
  - Calls harmonize_annotations() after marker correction if enabled

================================================================================
8. USAGE
================================================================================

Harmonization is applied automatically during data_harmonization.py if:
  annotation_harmonization:
    enabled: true

To disable, set enabled: false in config.yaml.

To run harmonization:
  python data_harmonization.py --config config.yaml

================================================================================
10. EXAMPLE TRANSFORMATIONS
================================================================================

Input:
  go/correct/segment-0/10,8/on-task/completely/very

Output:
  go/correct/probe-0/trial-10/distance-7/ONTASK/on-task/completely/very/confidence5/depth4

Input:
  nogo/incorrect/segment-14/31,0/spontaneous/a little/not at all

Output:
  nogo/incorrect/probe-14/trial-31/distance-0/OFFTASK/spontaneous/a little/not at all/confidence2/depth1

Original Probe Annotation:
  content_probe

Harmonized Probe Annotation:
  THOUGHT_PROBE/probe-0/ONTASK/on-task/completely/very/confidence5/depth4

================================================================================
11. NOTES FOR MAINTENANCE
================================================================================

- Original annotation content is PRESERVED in the harmonized format
- The harmonization adds standardized prefixes (probe-, trial-, distance-)
- ONTASK/OFFTASK is a binary classification added for easy filtering
- Non-trial annotations (probes, responses, etc.) are kept unchanged
- The harmonization is reversible by parsing the harmonized format

To add new content categories:
  1. Update config.yaml annotation_harmonization section
  2. If needed, update parse_trial_annotation() in marker_correction.py

To change ONTASK classification:
  1. Edit ontask_labels in config.yaml
  2. Re-run harmonization

================================================================================
