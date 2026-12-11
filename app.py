import streamlit as st
import pandas as pd
import os
import time
import threading
from datetime import datetime

import gspread
from google.oauth2.service_account import Credentials

# =========================================================
# CONFIGURATION
# =========================================================

TOTAL_TRIALS = 40

NUM_PARTICIPANTS = 40

SPREADSHEET_NAME = "TTS_MOS_Evaluation_Data"

WORKSHEET_NAME = "responses"

# Registry tab: remembers which name was given which set.
# It is created automatically if it does not exist.
REGISTRY_WORKSHEET_NAME = "participants"

REGISTRY_HEADERS = [
    "name_key",
    "participant_name",
    "participant_id",
    "assigned_at"
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ASSIGNMENTS_FILE = os.path.join(
    BASE_DIR,
    "assignments.csv"
)

EMOTIONS = [
    "Neutral",
    "Happy",
    "Sad",
    "Angry",
    "Surprised"
]

MOS_OPTIONS = [
    (1, "1 - Bad"),
    (2, "2 - Poor"),
    (3, "3 - Fair"),
    (4, "4 - Good"),
    (5, "5 - Excellent")
]

# =========================================================
# STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="TTS MOS Evaluation",
    page_icon="",
    layout="centered"
)

st.markdown("""
<style>

/* Disabled button */
div.stButton > button:disabled {
    background-color: #808080 !important;
    color: white !important;
    border: none !important;
}

/* Enabled button */
div.stButton > button:not(:disabled) {
    background-color: #16a34a !important;
    color: white !important;
    border: none !important;
}

/* Button styling */
div.stButton > button {
    height: 3em;
    width: 150px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD ASSIGNMENTS
# =========================================================

@st.cache_data
def load_assignments():

    if not os.path.isfile(ASSIGNMENTS_FILE):

        raise FileNotFoundError(
            "assignments.csv not found. "
            "Run assign.py first."
        )

    assignments = pd.read_csv(
        ASSIGNMENTS_FILE,
        dtype={
            "participant_id": str,
            "trial_id": str,
            "sample_type": str,
            "transcription": str
        }
    )

    required_columns = [
        "participant_id",
        "trial_index",
        "trial_id",
        "audio_path",
        "target_emotion",
        "sample_type",
        "transcription"
    ]

    for col in required_columns:

        if col not in assignments.columns:

            raise ValueError(
                f"Missing column in assignments.csv: {col}"
            )

    return assignments


try:

    assignments_df = load_assignments()

except Exception as e:

    st.error(str(e))
    st.stop()


# =========================================================
# VALIDATE ASSIGNMENT FILE
# =========================================================

valid_participants = [
    f"P{i:02d}"
    for i in range(1, NUM_PARTICIPANTS + 1)
]

if set(assignments_df["participant_id"]) != set(
    valid_participants
):

    st.error(
        "Invalid participant IDs in assignments.csv."
    )

    st.stop()

for pid, group in assignments_df.groupby("participant_id"):

    if len(group) != TOTAL_TRIALS:

        st.error(
            f"{pid} does not have exactly 40 assigned samples."
        )

        st.stop()

    if (group["sample_type"] == "Common").sum() != 10:

        st.error(
            f"{pid} does not have exactly 10 common samples."
        )

        st.stop()

    if (group["sample_type"] == "Unique").sum() != 30:

        st.error(
            f"{pid} does not have exactly 30 unique samples."
        )

        st.stop()


# =========================================================
# GOOGLE SHEETS CONNECTION
# =========================================================

def connect_sheets():

    credentials = Credentials.from_service_account_info(
        st.secrets["gcp_service_account"],
        scopes=[
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive"
        ]
    )

    client = gspread.authorize(credentials)

    spreadsheet = client.open(SPREADSHEET_NAME)

    responses_ws = spreadsheet.worksheet(WORKSHEET_NAME)

    try:

        registry_ws = spreadsheet.worksheet(
            REGISTRY_WORKSHEET_NAME
        )

    except gspread.exceptions.WorksheetNotFound:

        registry_ws = spreadsheet.add_worksheet(
            title=REGISTRY_WORKSHEET_NAME,
            rows=200,
            cols=len(REGISTRY_HEADERS)
        )

        registry_ws.append_row(
            REGISTRY_HEADERS,
            value_input_option="RAW"
        )

    return responses_ws, registry_ws


@st.cache_resource
def get_sheets():

    return connect_sheets()


try:

    sheet, registry_sheet = get_sheets()

except Exception as e:

    import traceback

    st.error(f"Unable to connect to Google Sheets: {type(e).__name__}")

    resp = getattr(e, "response", None)

    if resp is not None:
        st.code(resp.text[:1500])

    st.code(traceback.format_exc())

    st.stop()


# =========================================================
# HELPER: LOAD PARTICIPANT ASSIGNMENTS
# =========================================================

def get_participant_assignments(pid):

    participant_df = assignments_df[
        assignments_df["participant_id"] == pid
    ].copy()

    participant_df = participant_df.sort_values(
        "trial_index"
    ).reset_index(drop=True)

    return participant_df


# =========================================================
# HELPER: NAME -> PARTICIPANT SET (automatic assignment)
# =========================================================

@st.cache_resource
def get_assign_lock():

    return threading.Lock()


def normalize_name(name):

    # "  Asha   Rao " and "asha rao" count as the same person
    return " ".join(name.lower().split())


def get_or_assign_participant(name):
    """
    Returns the participant set (e.g. 'P07') for this name.

    - A name seen before gets the same set back (so they can resume).
    - A new name gets the lowest-numbered set not used yet.
    - Returns None if all sets are already taken.
    """

    name_key = normalize_name(name)

    # the lock stops two people who click Start at the same moment
    # from being given the same set
    with get_assign_lock():

        registry = registry_sheet.get_all_records()

        for row in registry:

            if str(row.get("name_key", "")).strip() == name_key:

                return str(row.get("participant_id", "")).strip()

        used = {
            str(row.get("participant_id", "")).strip()
            for row in registry
        }

        # also treat any set that already has saved responses as used
        for row in sheet.get_all_records():

            used.add(str(row.get("participant_id", "")).strip())

        for candidate in valid_participants:

            if candidate not in used:

                registry_sheet.append_row(
                    [
                        name_key,
                        name.strip(),
                        candidate,
                        datetime.now().isoformat()
                    ],
                    value_input_option="RAW"
                )

                return candidate

    return None


# =========================================================
# HELPER: LOAD PARTICIPANT PROGRESS
# =========================================================

def load_progress(pid):

    try:

        records = sheet.get_all_records()

        user_rows = [
            row for row in records
            if str(row.get("participant_id", "")).strip() == pid
        ]

        if not user_rows:

            return {
                "trial_index": 0,
                "completed": False
            }

        trial_indices = []

        for row in user_rows:

            try:

                trial_indices.append(
                    int(row["trial_index"])
                )

            except (ValueError, TypeError, KeyError):

                continue

        if not trial_indices:

            return {
                "trial_index": 0,
                "completed": False
            }

        completed = any(
            str(row.get("completed", "")).strip().lower()
            in ["true", "1", "yes"]
            for row in user_rows
        )

        next_trial = max(trial_indices) + 1

        return {
            "trial_index": min(next_trial, TOTAL_TRIALS),
            "completed": completed
        }

    except Exception as e:

        raise RuntimeError(
            f"Could not retrieve participant progress: {e}"
        )


# =========================================================
# HELPER: SAVE RESPONSE
# =========================================================

def save_response(row, retries=5):

    for attempt in range(retries):

        try:

            sheet.append_row(
                row,
                value_input_option="USER_ENTERED"
            )

            return True

        except Exception as e:

            print(
                f"Save attempt {attempt + 1} failed: {e}"
            )

            if attempt < retries - 1:
                time.sleep(2)

    return False


# =========================================================
# SESSION INITIALIZATION
# =========================================================

if "participant_id" not in st.session_state:

    st.session_state.participant_id = None

if "participant_name" not in st.session_state:

    st.session_state.participant_name = None

if "participant_trials" not in st.session_state:

    st.session_state.participant_trials = None

if "trial_index" not in st.session_state:

    st.session_state.trial_index = 0


# =========================================================
# INSTRUCTIONS AND LOGIN (NAME ONLY)
# =========================================================

if st.session_state.participant_id is None:

    st.title("TTS Speech Quality Evaluation")

    st.markdown("""
## Instructions

Welcome to the TTS Speech Quality Evaluation Study.

You will listen to **40 synthesized speech samples** generated
using a trained Text-to-Speech (TTS) model.

For every audio sample, the intended text (transcription) is shown
below the audio player. Please answer the following questions.

### Question 1: Speech Quality

Rate the overall quality of the generated speech.

| Rating | Description |
|--------|-------------|
| 1      | Bad         |
| 2      | Poor        |
| 3      | Fair        |
| 4      | Good        |
| 5      | Excellent   |

### Question 2: Emotion Identification

Identify the emotion that you perceive in the audio.

- Neutral
- Happy
- Sad
- Angry
- Surprised

### Important Guidelines

- Listen carefully to the entire audio sample.
- You can replay each audio as many times as needed.
- Select one rating for speech quality.
- Select one perceived emotion.
- There are no right or wrong answers.
- Please provide your honest opinion.
- Headphones are recommended.

### Additional Information

- Total audio samples: 40.
- Estimated duration: 30 to 40 minutes.
- Responses are saved after each trial.
- If you accidentally refresh the page, enter the same name
  to resume where you left off.

Thank you for participating.
""")

    st.divider()

    participant_name = st.text_input(
        "Enter your full name:",
        placeholder="Your name"
    )

    st.caption(
        "Use your full name, and use exactly the same name if you "
        "come back later to resume."
    )

    if st.button("Start / Resume"):

        if participant_name.strip() == "":

            st.warning(
                "Please enter your name."
            )

        else:

            try:

                participant_id = get_or_assign_participant(
                    participant_name
                )

                if participant_id is None:

                    st.error(
                        "All evaluation slots are already taken. "
                        "Please contact the study organizer."
                    )

                    st.stop()

                progress = load_progress(participant_id)

                if progress["completed"]:

                    st.success(
                        "You have already completed this study. "
                        "Thank you!"
                    )

                    st.stop()

                participant_trials = (
                    get_participant_assignments(
                        participant_id
                    )
                )

                st.session_state.participant_id = (
                    participant_id
                )

                st.session_state.participant_name = (
                    participant_name.strip()
                )

                st.session_state.participant_trials = (
                    participant_trials.to_dict("records")
                )

                st.session_state.trial_index = (
                    progress["trial_index"]
                )

                st.rerun()

            except Exception as e:

                st.error(
                    f"Unable to start evaluation: {e}"
                )

    st.stop()


# =========================================================
# PARTICIPANT SESSION
# =========================================================

pid = st.session_state.participant_id

participant_name = st.session_state.participant_name

participant_trials = st.session_state.participant_trials

trial_pos = st.session_state.trial_index


# =========================================================
# COMPLETION PAGE
# =========================================================

if trial_pos >= TOTAL_TRIALS:

    st.title("Evaluation Completed!")

    st.success(
        "Thank you for completing all 40 audio samples."
    )

    st.markdown("""
Your responses have been recorded successfully.

Thank you for contributing to this study.
""")

    st.stop()


# =========================================================
# CURRENT TRIAL
# =========================================================

trial = participant_trials[trial_pos]

trial_id = str(trial["trial_id"])

audio_path = str(trial["audio_path"])

if not os.path.isabs(audio_path):

    audio_path = os.path.join(BASE_DIR, audio_path)

audio_filename = os.path.basename(audio_path)

sample_type = str(trial["sample_type"])

transcription = str(trial["transcription"])


# =========================================================
# PROGRESS DISPLAY
# =========================================================

st.title("TTS Speech Quality Evaluation")

st.markdown(
    f"**Participant:** {participant_name}"
)

st.markdown(
    f"## Trial {trial_pos + 1} of {TOTAL_TRIALS}"
)

st.progress(
    (trial_pos + 1) / TOTAL_TRIALS
)

st.caption(
    f"{trial_pos} of {TOTAL_TRIALS} trials completed"
)

st.divider()


# =========================================================
# AUDIO PLAYBACK
# =========================================================

st.markdown("### Listen to the audio sample")

if not os.path.isfile(audio_path):

    st.error(
        f"Audio file not found: {audio_filename}"
    )

    st.stop()

with open(audio_path, "rb") as audio_file:

    audio_bytes = audio_file.read()

st.audio(
    audio_bytes,
    format="audio/wav"
)

st.markdown("**Transcription:**")

# escape "$" so Streamlit doesn't treat it as LaTeX
st.info(transcription.replace("$", "\\$"))


# =========================================================
# QUESTION 1: MOS RATING
# =========================================================

st.divider()

st.markdown(
    "### 1. How would you rate the overall quality of this speech?"
)

st.caption(
    "| 1 = Bad | 2 = Poor | 3 = Fair | 4 = Good | 5 = Excellent |"
)

mos_rating = st.radio(
    "Select your rating:",
    options=MOS_OPTIONS,
    format_func=lambda x: x[1],
    index=None,
    horizontal=True,
    key=f"mos_{pid}_{trial_pos}"
)


# =========================================================
# QUESTION 2: EMOTION IDENTIFICATION
# =========================================================

st.divider()

st.markdown(
    "### 2. Which emotion do you perceive in this speech?"
)

perceived_emotion = st.radio(
    "Select the perceived emotion:",
    options=EMOTIONS,
    index=None,
    key=f"emotion_{pid}_{trial_pos}"
)


# =========================================================
# CHECK RESPONSE COMPLETENESS
# =========================================================

all_rated = (
    mos_rating is not None
    and perceived_emotion is not None
)


# =========================================================
# NEXT BUTTON
# =========================================================

st.divider()

next_button = st.button(
    "Next →",
    disabled=not all_rated
)

if next_button:

    is_last_trial = (
        trial_pos == TOTAL_TRIALS - 1
    )

    response_row = [

        pid,

        participant_name,

        int(trial_pos),

        trial_id,

        audio_filename,

        sample_type,

        int(mos_rating[0]),

        str(perceived_emotion),

        str(trial["target_emotion"]),

        datetime.now().isoformat(),

        is_last_trial

    ]

    success = save_response(response_row)

    if success:

        st.session_state.trial_index += 1

        st.rerun()

    else:

        st.error(
            "Unable to save your response. "
            "Please try clicking Next again."
        )
