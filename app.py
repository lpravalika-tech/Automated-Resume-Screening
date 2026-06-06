import streamlit as st
import pandas as pd
import os
import re
import hashlib
import matplotlib.pyplot as plt
from utils import extract_text_from_pdf, extract_text_from_docx, clean_text
from model import predict_category
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
st.set_page_config(page_title="AI Resume Screener", layout="wide")

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #000000, #0f2027, #203a43);
}
h1 {
    color: #00FFFF !important;
    text-align: center;
    font-weight: bold;
}

h2,h3,h4,h5,h6 {
    color: #00FFFF !important;
}
label {
    color: white !important;
    font-weight: bold !important;
    font-size: 16px !important;
}
section[data-testid="stSidebar"] {
    background-color: #111111;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}
.stSelectbox div[data-baseweb="select"] {
    background-color: white;
    color: black !important;
}
.stTextInput input {
    background-color: white;
    color: black !important;
}
.stTextInput input[type="password"] {
    color: black !important;
}
.stTextArea textarea {
    background-color: white;
    color: black !important;
}
.stFileUploader {
    color: white !important;
}

div.stButton > button {
    background: #00FFFF;
    color: black;
    border-radius: 10px;
    font-weight: bold;
    width: 100%;
}
.stSuccess, .stWarning, .stError {
    color: black !important;
}
.stRadio label {
    color: white !important;
}
.stSlider label {
    color: white !important;
}

</style>
""", unsafe_allow_html=True)
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()
SKILLS_DB = [
    "python","java","c","c++","sql","machine learning","deep learning",
    "html","css","javascript","react","node","django","flask",
    "pandas","numpy","excel"
]

def extract_skills(text):
    text = text.lower()
    return [s for s in SKILLS_DB if s in text]
def extract_email(text):
    match = re.findall(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text)
    return match[0] if match else "Not Found"
def detect_role(jd):
    jd = jd.lower()
    if "data" in jd or "machine learning" in jd:
        return "Data Scientist"
    elif "frontend" in jd or "react" in jd:
        return "Frontend Developer"
    elif "backend" in jd or "java" in jd:
        return "Backend Developer"
    else:
        return "Software Engineer"
USER_FILE = "users.csv"

def load_users():
    if not os.path.exists(USER_FILE):
        df = pd.DataFrame(columns=["username","password","role"])
        df.to_csv(USER_FILE,index=False)
        return df
    df = pd.read_csv(USER_FILE)
    if "role" not in df.columns:
        df["role"] = "HR"
        df.to_csv(USER_FILE,index=False)
    return df

def save_user(username,password,role):
    df = load_users()
    if username in df["username"].values:
        return False
    df.loc[len(df)] = [username, hash_password(password), role]
    df.to_csv(USER_FILE,index=False)
    return True

def authenticate(username,password,role):
    df = load_users()
    return ((df["username"]==username)&
            (df["password"]==hash_password(password))&
            (df["role"]==role)).any()

if "logged_in" not in st.session_state:
    st.session_state.logged_in=False
    st.session_state.role=None
if not st.session_state.logged_in:
    st.title("🟢 LOGIN PORTAL")
    role = st.selectbox("Role",["HR","Candidate"])
    option = st.selectbox("Option",["Login","Signup"])
    username = st.text_input("Email")
    password = st.text_input("Password",type="password")
    if option=="Signup":
        if st.button("Create Account"):
            if save_user(username,password,role):
                st.success("Account Created")
            else:
                st.warning("User Exists")

    if option=="Login":
        if st.button("Login"):
            if authenticate(username,password,role):
                st.session_state.logged_in=True
                st.session_state.role=role
                st.session_state.username=username
                st.rerun()
            else:
                st.error("Invalid Credentials")
else:
    st.sidebar.title("Navigation")
    if st.sidebar.button("Logout"):
        st.session_state.logged_in=False
        st.rerun()
    if st.session_state.role=="HR":
        menu = st.sidebar.radio("Menu",[
            "🏠 Home","📤 Screening","📊 Dashboard","🔍 Resume Viewer"
        ])
        if menu=="🏠 Home":
            st.title(" Smart Hiring Dashboard")
            st.markdown("### AI-Powered Resume Screening System")
            col1, col2 = st.columns([2,1])
            with col1:
                st.markdown("""
<div style="color:white;">

<h3>🎯 Hire Smarter, Faster, Better</h3>

<ul>
<li>📄 Screen resumes instantly</li>
<li>🧠 AI skill matching</li>
<li>📊 Analytics dashboard</li>
<li>🎯 Select best candidates</li>
</ul>

</div>
""", unsafe_allow_html=True)

            with col2:
                st.success("✔ Fast\n✔ Smart\n✔ Accurate")
        elif menu=="📤 Screening":

            jd = st.text_area("Job Description")
            company = st.text_input("🏢 Company Name")
            files = st.file_uploader("Upload Resumes",accept_multiple_files=True)
            threshold = st.slider("Selection Threshold",0,100,50)

            if st.button("Process"):

                jd_clean = clean_text(jd)
                jd_skills = extract_skills(jd)
                role_name = detect_role(jd)
                data=[]
                for file in files:
                    text = extract_text_from_pdf(file) if file.type=="application/pdf" else extract_text_from_docx(file)
                    data.append({
                        "Resume":file.name,
                        "Email":extract_email(text),
                        "Skills":extract_skills(text),
                        "Clean":clean_text(text)
                    })
                df = pd.DataFrame(data)
                vectorizer = TfidfVectorizer()
                vectors = vectorizer.fit_transform(df["Clean"].tolist()+[jd_clean])
                jd_vec = vectors[-1]
                scores, reasons, categories, suggestions = [],[],[],[]
                for i in range(len(df)):
                    sim = cosine_similarity(vectors[i], jd_vec)[0][0]
                    skills = df.iloc[i]["Skills"]
                    matched = list(set(skills)&set(jd_skills))
                    missing = list(set(jd_skills)-set(skills))
                    score = int((sim*50)+(len(matched)/(len(jd_skills)+1))*50)
                    score = min(score+30,100)
                    scores.append(score)
                    categories.append(predict_category(df.iloc[i]["Clean"]))
                    if score >= threshold:
                        reasons.append(f"Selected for {role_name} at {company}")
                        suggestions.append("Prepare for interview and strengthen core concepts.")
                    else:
                        reasons.append(f"Rejected: Missing {', '.join(missing[:5])}")
                        suggestions.append(f"Learn: {', '.join(missing[:5])}")

                df["Match %"]=scores
                df["Category"]=categories
                df["Reason"]=reasons
                df["Suggestion"]=suggestions
                df["Company"]=company
                df["Role"]=role_name
                df["Status"]=df["Match %"].apply(lambda x:"Selected" if x>=threshold else "Rejected")

                df = df.sort_values(by="Match %",ascending=False)

                st.session_state["df"]=df
                df.to_csv("results.csv",index=False)
                st.success(f"🏆 Top Candidate: {df.iloc[0]['Resume']} → {role_name} at {company}")
                st.dataframe(df)
        elif menu=="📊 Dashboard":
            if "df" in st.session_state:
                df = st.session_state["df"]
                st.subheader("📊 Hiring Analytics Dashboard")
                st.markdown("### 🟢 Selection Distribution")
                st.write("Shows % of selected vs rejected candidates")
                fig1, ax1 = plt.subplots()
                ax1.pie(df["Status"].value_counts(), labels=df["Status"].value_counts().index, autopct='%1.1f%%')
                st.pyplot(fig1)
                st.markdown("### 📈 Score Trend")
                st.write("Shows variation in candidate scores")
                fig2, ax2 = plt.subplots()
                ax2.plot(df["Match %"].values)
                ax2.set_xlabel("Candidates")
                ax2.set_ylabel("Match %")
                st.pyplot(fig2)
        elif menu=="🔍 Resume Viewer":
            if "df" in st.session_state:
                df = st.session_state["df"]
                filter_opt = st.selectbox("Filter",["All","Selected","Rejected"])
                if filter_opt!="All":
                    df = df[df["Status"]==filter_opt]
                name = st.selectbox("Select Resume",df["Resume"])
                row = df[df["Resume"]==name].iloc[0]
                st.markdown(f"<h4 style='color:white;'>📧 Email: {row['Email']}</h4>", unsafe_allow_html=True)

                st.markdown(f"<h4 style='color:white;'>🏢 Company: {row['Company']}</h4>", unsafe_allow_html=True)

                st.markdown(f"<h4 style='color:white;'>💼 Role: {row['Role']}</h4>", unsafe_allow_html=True)

                st.markdown(f"<h4 style='color:white;'>📊 Score: {row['Match %']}%</h4>", unsafe_allow_html=True)

                st.markdown(f"<h4 style='color:white;'>🎯 Status: {row['Status']}</h4>", unsafe_allow_html=True)

                st.markdown(f"<h4 style='color:white;'>💡 Reason: {row['Reason']}</h4>", unsafe_allow_html=True)

                st.markdown(f"<h4 style='color:white;'>📚 Suggestion: {row['Suggestion']}</h4>", unsafe_allow_html=True)
    else:
        st.title("🎓 Candidate Portal")
        if os.path.exists("results.csv"):
            df = pd.read_csv("results.csv")
            email = st.text_input("Enter Email")
            if st.button("Check Status"):
                result = df[df["Email"]==email]
                if not result.empty:
                    row = result.iloc[0]
                    st.subheader("📋 Result")
                    st.write("🏢 Company:",row["Company"])
                    st.write("💼 Role:",row["Role"])
                    st.write("📊 Score:",row["Match %"])
                    st.write("🎯 Status:",row["Status"])
                    st.write("💡 Reason:",row["Reason"])
                    st.write("📚 Suggestion:",row["Suggestion"])
                    if row["Status"]=="Selected":
                        st.success("🎉 You are Selected!")
                    else:
                        st.error("❌ Not Selected")
                else:
                    st.warning("No record found")
