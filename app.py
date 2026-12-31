import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.units import inch
from io import BytesIO
from datetime import datetime

# PAGE CONFIG
st.set_page_config(
    page_title="Student Performance System",
    page_icon="🎓",
    layout="wide"
)

# DESIGN
st.markdown("""
<style>
/* Keep the original dark theme */
.stApp {
    background: #0B1120;
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background: #111827;
}

/* Make headings clear without changing the layout */
h1, h2, h3,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    color: #60A5FA !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

/* Make small labels and normal text readable */
.stApp, .stApp p, .stApp label,
[data-testid="stWidgetLabel"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stCaptionContainer"] {
    color: #F1F5F9 !important;
    opacity: 1 !important;
}

/* Keep metric cards as they were; clarify their labels and values */
[data-testid="stMetric"] {
    background: #172238;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #263852;
}
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #F8FAFC !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

/* Make marks and entered values readable in input boxes */
.stApp input,
.stApp textarea,
.stApp [data-baseweb="select"] div {
    color: #F8FAFC !important;
}
.stApp input,
.stApp textarea {
    background-color: #172238 !important;
}

/* Keep the typing cursor visible in text fields and searchable select boxes */
.stApp input,
.stApp textarea,
.stApp [contenteditable="true"],
.stApp [role="textbox"],
.stApp [role="combobox"],
.stApp [data-baseweb="select"] input {
    caret-color: #38BDF8 !important;
}

/* Keep the selected student name and dropdown search text readable */
.stApp [data-baseweb="select"] *,
.stApp [role="listbox"] *,
.stApp [role="option"] {
    color: #F8FAFC !important;
    opacity: 1 !important;
}

/* Delete Student Record: keep this select box dark and its text/caret clear */
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: #172238 !important;
    border-color: #263852 !important;
}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] input {
    background-color: transparent !important;
    color: #F8FAFC !important;
    caret-color: #38BDF8 !important;
}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] [data-testid="stSelectbox"] {
    color: #F8FAFC !important;
}
.stApp [role="listbox"] {
    background-color: #172238 !important;
}
.stApp [role="option"] {
    background-color: #172238 !important;
    color: #F8FAFC !important;
}
.stApp [role="option"]:hover {
    background-color: #263852 !important;
}

/* Make CSV and PDF download buttons visible before hover */
.stApp [data-testid="stDownloadButton"] button {
    background: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #3B82F6 !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}
.stApp [data-testid="stDownloadButton"] button p,
.stApp [data-testid="stDownloadButton"] button span {
    color: #FFFFFF !important;
    opacity: 1 !important;
}
.stApp [data-testid="stDownloadButton"] button:hover {
    background: #1D4ED8 !important;
    color: #FFFFFF !important;
}

/* Keep the original button design */
.stButton > button {
    background: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}
.stButton > button:hover {
    background: #1D4ED8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# PROJECT PATHS
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "03_models" / "01_student_performance_model.pkl"
CSV_PATH = BASE_DIR / "student_records.csv"

# LOAD MODEL
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# CSV STORAGE
COLUMNS = [
    "Name", "Study Hours", "Attendance",
    "Previous Marks", "Assignment Marks",
    "Test Marks", "Predicted Final Marks"
]

def load_records():
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        for col in COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df[COLUMNS]
    return pd.DataFrame(columns=COLUMNS)

def save_records(df):
    df.to_csv(CSV_PATH, index=False)
# PDF REPORT GENERATOR
def generate_pdf(student):

    buffer = BytesIO()

    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    # Header
    pdf.setFillColor(colors.HexColor("#0B1120"))
    pdf.rect(0, height - 130, width, 130, fill=1)

    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawString(50, height - 55, "STUDENT PERFORMANCE REPORT")

    pdf.setFont("Helvetica", 11)
    pdf.drawString(50, height - 80, "Machine Learning Based Prediction System")

    # Student Details
    pdf.setFillColor(colors.black)
    y = height - 175

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, y, "Student Information")

    y -= 35

    details = [
        ("Student Name", student["Name"]),
        ("Study Hours", f'{student["Study Hours"]} Hours'),
        ("Attendance", f'{student["Attendance"]}%'),
        ("Previous Marks", student["Previous Marks"]),
        ("Assignment Marks", student["Assignment Marks"]),
        ("Test Marks", student["Test Marks"]),
    ]

    pdf.setFont("Helvetica", 12)

    for label, value in details:
        pdf.drawString(60, y, f"{label}: {value}")
        y -= 28

    # Prediction Result
    y -= 20

    pdf.setFillColor(colors.HexColor("#2563EB"))
    pdf.rect(45, y - 65, width - 90, 90, fill=1)

    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 15)
    pdf.drawString(65, y, "PREDICTED FINAL MARKS")

    pdf.setFont("Helvetica-Bold", 24)
    pdf.drawString(
        65, y - 40,
        f'{student["Predicted Final Marks"]} / 100'
    )

    # Footer
    pdf.setFillColor(colors.black)
    pdf.setFont("Helvetica", 9)
    pdf.drawString(
        50, 40,
        f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M')}"
    )

    pdf.drawString(50, 25, "Student Performance Prediction System")

    pdf.save()

    buffer.seek(0)

    return buffer
if "student_records" not in st.session_state:
    st.session_state.student_records = load_records()

# SIDEBAR
st.sidebar.title("🎓 Student Portal")
st.sidebar.caption("Machine Learning Based System")

page = st.sidebar.radio(
    "NAVIGATION",
    ["Home", "Student Prediction", "Student Records",
     "Performance Analytics", "About Project"]
)

st.sidebar.divider()
st.sidebar.success("🤖 ML Model Active")

records = st.session_state.student_records

# HOME
if page == "Home":

    st.title("🎓 Student Performance System")
    st.write("AI Powered Student Performance Dashboard")
    st.divider()

    average = (
        pd.to_numeric(records["Predicted Final Marks"], errors="coerce").mean()
        if not records.empty else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", len(records))
    col2.metric("Average Marks", f"{average:.2f}")
    col3.metric("Machine Learning", "Active")

    st.divider()
    st.subheader("Welcome to Student Portal")

    col1, col2, col3 = st.columns(3)
    col1.info("🎓 Student Management")
    col2.info("🤖 Marks Prediction")
    col3.info("📊 Performance Analytics")

    st.write("")
    st.caption("Predict, manage and analyze student performance.")

# STUDENT PREDICTION
elif page == "Student Prediction":

    st.title("🎯 Student Performance Prediction")
    st.write("Enter student details to predict final marks.")
    st.divider()

    name = st.text_input("Student Name")

    col1, col2 = st.columns(2)

    with col1:
        study_hours = st.number_input(
            "Study Hours", 0.0, 24.0, 5.0
        )
        attendance = st.number_input(
            "Attendance (%)", 0, 100, 80
        )
        previous_marks = st.number_input(
            "Previous Marks", 0, 100, 60
        )

    with col2:
        assignment_marks = st.number_input(
            "Assignment Marks", 0, 100, 70
        )
        test_marks = st.number_input(
            "Test Marks", 0, 100, 75
        )

    st.divider()

    if st.button("Predict Final Marks", use_container_width=True):

        if not name.strip():
            st.warning("Please enter student name.")

        else:
            input_data = pd.DataFrame({
                "Study_Hours": [study_hours],
                "Attendance": [attendance],
                "Previous_Marks": [previous_marks],
                "Assignment_Marks": [assignment_marks],
                "Test_Marks": [test_marks]
            })

            prediction = float(model.predict(input_data)[0])
            prediction = max(0, min(100, prediction))

            student_record = {
                "Name": name.strip(),
                "Study Hours": study_hours,
                "Attendance": attendance,
                "Previous Marks": previous_marks,
                "Assignment Marks": assignment_marks,
                "Test Marks": test_marks,
                "Predicted Final Marks": round(prediction, 2)
            }

            new_record = pd.DataFrame([student_record])

            st.session_state.student_records = pd.concat(
                [records, new_record], ignore_index=True
            )

            save_records(st.session_state.student_records)

            st.success("Prediction completed successfully!")
            st.metric("Predicted Final Marks", f"{prediction:.2f} / 100")
            st.info("Student record saved successfully.")
            pdf_file = generate_pdf(student_record)

            st.download_button(
                label="📄 Download Student PDF Report",
                data=pdf_file,
                file_name=f"{name.strip()}_Performance_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

# STUDENT RECORDS
elif page == "Student Records":

    st.title("📋 Student Records")
    st.write("Search and manage student information.")
    st.divider()

    if not records.empty:

        search = st.text_input("🔍 Search Student")

        display_records = records[
            records["Name"].astype(str).str.contains(
                search, case=False, na=False, regex=False
            )
        ]

        st.dataframe(display_records, use_container_width=True)

        st.caption(f"Total Records: {len(records)}")

        st.download_button(
            "📥 Download CSV",
            records.to_csv(index=False).encode("utf-8"),
            "student_records.csv",
            "text/csv"
        )

        st.divider()
        st.subheader("Delete Student Record")

        selected = st.selectbox(
            "Select Student",
            range(len(records)),
            format_func=lambda i: f"{i + 1}. {records.iloc[i]['Name']}"
        )

        if st.button("🗑️ Delete Record"):

            updated_records = records.drop(
                records.index[selected]
            ).reset_index(drop=True)

            st.session_state.student_records = updated_records
            save_records(updated_records)

            st.success("Record deleted successfully.")
            st.rerun()

    else:
        st.info("No student records available.")

# PERFORMANCE ANALYTICS
elif page == "Performance Analytics":

    st.title("📊 Performance Analytics")
    st.divider()

    if not records.empty:

        marks = pd.to_numeric(
            records["Predicted Final Marks"], errors="coerce"
        ).dropna()

        col1, col2, col3 = st.columns(3)

        col1.metric("Average Marks", f"{marks.mean():.2f}")
        col2.metric("Highest Marks", f"{marks.max():.2f}")
        col3.metric("Lowest Marks", f"{marks.min():.2f}")

        st.divider()
        st.subheader("Student Performance Chart")

        chart_data = records.copy()
        chart_data["Predicted Final Marks"] = pd.to_numeric(
            chart_data["Predicted Final Marks"], errors="coerce"
        )

        st.bar_chart(
            chart_data.set_index("Name")["Predicted Final Marks"]
        )

    else:
        st.info("No data available for analytics.")

# ABOUT PROJECT
elif page == "About Project":

    st.title("ℹ️ About Project")
    st.write(
        "Student Performance Prediction is a "
        "Machine Learning based application."
    )

    st.divider()
    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - Streamlit
    - Scikit-learn
    - Linear Regression
    - Joblib
    - CSV Storage
    """)

    st.subheader("Project Objective")

    st.write(
        "The objective is to predict students' final marks "
        "using study hours, attendance, previous marks, "
        "assignment marks and test marks."
    )

    st.caption("Student Performance Prediction System | 2026")