import os
from datetime import date
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from attendance_core import ROSTER, SUBJECTS, IDS, train_models, verify, mark, demo_records, frame

load_dotenv()
APP_NAME = os.getenv('APP_NAME', 'SnapClass Demo')
st.set_page_config(page_title=APP_NAME, page_icon='📘', layout='wide')

@st.cache_resource
def get_models():
    return train_models()

if 'records' not in st.session_state:
    st.session_state.records = demo_records()
if 'attempt' not in st.session_state:
    st.session_state.attempt = 0

st.sidebar.title('📘 ' + APP_NAME)
st.sidebar.caption('SMART ATTENDANCE • PORTFOLIO DEMO')
page = st.sidebar.radio('Navigation', ['Overview', 'Mark attendance', 'Attendance reports', 'How it works'])
st.sidebar.divider()
st.sidebar.info('Demo only • fictional roster • synthetic features • session-only storage')
if st.sidebar.button('Reset sample data'):
    st.session_state.records = demo_records()
    st.session_state.attempt = 0
    st.rerun()

records = frame(st.session_state.records)
today = str(date.today())
if page == 'Overview':
    st.title('Attendance dashboard')
    st.caption('Manage classroom check-ins and explore a two-model AI verification workflow.')
    a,b,c,d = st.columns(4)
    a.metric('Demo students', len(ROSTER))
    b.metric('Subjects', len(SUBJECTS))
    c.metric('Check-ins today', int((records['Date'] == today).sum()))
    d.metric('Total records', len(records))
    st.subheader('Attendance activity')
    left,right = st.columns(2)
    with left:
        st.caption('Check-ins by date')
        if not records.empty: st.bar_chart(records.groupby('Date').size().rename('Check-ins'))
        else: st.info('No records yet.')
    with right:
        st.caption('Check-ins by subject')
        if not records.empty: st.bar_chart(records.groupby('Subject').size().rename('Check-ins'))
        else: st.info('No records yet.')
    st.subheader('Recent check-ins')
    st.dataframe(records.sort_values(['Date','Time'], ascending=False).head(10), hide_index=True, use_container_width=True)

elif page == 'Mark attendance':
    st.title('Mark attendance')
    st.caption('Choose a fictional student and subject, then test the verification workflow.')
    left,right = st.columns(2)
    with left:
        student = st.selectbox('Student', IDS, format_func=lambda x: f'{x} — {ROSTER[x]}')
        subject = st.selectbox('Subject', SUBJECTS)
    with right:
        day = st.date_input('Class date', value=date.today())
        method = st.radio('Check-in method', ['AI verification demo', 'Manual demo'])
    if method == 'AI verification demo':
        st.info('These are generated numeric feature vectors, not actual face images or voice recordings. The confidence values describe synthetic classification only.')
        scenario = st.radio('Test scenario', ['Matching samples', 'Mismatched voice sample', 'Mismatched face sample'], horizontal=True)
        threshold = st.slider('Minimum model confidence', .5, .95, .7, .05)
        if st.button('Verify and mark attendance', type='primary'):
            other = IDS[(IDS.index(student)+1) % len(IDS)]
            face_id = other if scenario == 'Mismatched face sample' else student
            voice_id = other if scenario == 'Mismatched voice sample' else student
            st.session_state.attempt += 1
            ok, details = verify(get_models(), student, face_id, voice_id, threshold, st.session_state.attempt)
            cols = st.columns(2)
            for col,(name,result) in zip(cols, details.items()):
                col.metric(name, f"{result['confidence']:.1%}")
                col.caption(f"Predicted label: {result['predicted']}")
            if ok:
                if mark(st.session_state.records, student, subject, day, 'Synthetic SVM verification'):
                    st.success('Both classifiers passed. Attendance recorded.')
                else: st.warning('Attendance already recorded for this date and subject.')
            else: st.error('Verification rejected. No attendance record created.')
    elif st.button('Record manual check-in', type='primary'):
        if mark(st.session_state.records, student, subject, day): st.success('Attendance recorded.')
        else: st.warning('Attendance already recorded for this date and subject.')

elif page == 'Attendance reports':
    st.title('Attendance reports')
    st.caption('Filter the sample classroom register and export your results.')
    a,b = st.columns(2)
    with a: subject_filter = st.selectbox('Filter subject', ['All subjects'] + SUBJECTS)
    with b: student_filter = st.selectbox('Filter student', ['All students'] + IDS)
    view = records.copy()
    if subject_filter != 'All subjects': view = view[view['Subject'] == subject_filter]
    if student_filter != 'All students': view = view[view['Student ID'] == student_filter]
    st.metric('Matching records', len(view))
    st.dataframe(view.sort_values(['Date','Time'], ascending=False), hide_index=True, use_container_width=True)
    st.download_button('Download attendance CSV', view.to_csv(index=False).encode('utf-8'), 'attendance.csv', 'text/csv')
    st.caption('Counts represent recorded check-ins, not attendance percentages. A full class schedule would be required for percentages.')

else:
    st.title('How the project works')
    st.markdown('''### Architecture
    Streamlit UI → synthetic feature generator → StandardScaler → two SVM classifiers → decision rule → attendance register.

    Each classifier is trained on 420 generated vectors with 12 features and six fictional class labels. The two models use independent feature spaces. A check-in passes only if both models predict the claimed label and both scores meet the confidence threshold.

    ### Key concepts
    - **SVM:** supervised classifier using an RBF kernel to separate feature patterns.
    - **Feature scaling:** standardization before classification.
    - **Decision rule:** both predictions must agree with the selected student.
    - **Duplicate protection:** one check-in per student, subject and date.
    - **Streamlit session state:** stores demo records during the browser session.

    ### Scope and limitations
    This is a new educational prototype inspired by the SnapClass attendance project. It is not the original Dlib/Resemblyzer implementation. It does not collect, recognize, or verify actual faces or voices. Synthetic confidence is not real-world accuracy. There is no login, persistent database, production security, or real-world identity verification. Refreshing or restarting the session can reset data.
    ''')
    st.markdown('[Original project reference](https://github.com/shradha-khapra/ai-attendance-project-app)')
