import streamlit as st
import fitz
import re
from io import StringIO

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Resume Intelligence",
    page_icon="📄",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main-title {
    font-size: 42px;
    font-weight: 700;
    text-align: center;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    margin-bottom: 30px;
}

.skill-box {
    padding: 10px;
    border-radius: 10px;
    margin: 5px;
    border: 1px solid #ddd;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">📄 AI Resume Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Resume Analysis & Job Recommendation System'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload your resume and get resume analysis, ATS compatibility, "
    "semantic job matching, skill-gap analysis, interview questions "
    "and a career roadmap."
)


# ============================================================
# JOB DATABASE
# ============================================================

JOB_DATABASE = {

    "AI/ML Intern": {
        "description": """
        Python machine learning artificial intelligence data science
        pandas numpy scikit-learn tensorflow pytorch statistics
        deep learning natural language processing computer vision
        """
    },

    "Software Developer Intern": {
        "description": """
        C++ Java Python programming data structures algorithms
        object oriented programming problem solving Git GitHub
        software development debugging
        """
    },

    "Web Developer Intern": {
        "description": """
        HTML CSS JavaScript React frontend backend web development
        Node.js Express database SQL Git GitHub responsive design
        """
    },

    "Data Analyst Intern": {
        "description": """
        Python SQL Excel statistics data analysis pandas numpy
        matplotlib visualization Power BI Tableau data cleaning
        """
    },

    "Python Developer Intern": {
        "description": """
        Python programming Django Flask FastAPI APIs SQL Git
        object oriented programming automation scripting
        """
    },

    "Data Science Intern": {
        "description": """
        Python statistics machine learning pandas numpy
        scikit-learn data visualization SQL data analysis
        """
    }
}


# ============================================================
# SKILLS DATABASE
# ============================================================

SKILLS = [

    "python",
    "c",
    "c++",
    "java",
    "javascript",

    "html",
    "css",
    "react",
    "node.js",
    "express",

    "sql",
    "mongodb",

    "git",
    "github",

    "data structures",
    "algorithms",
    "oops",

    "machine learning",
    "deep learning",
    "artificial intelligence",
    "natural language processing",
    "computer vision",

    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "pytorch",

    "matplotlib",
    "seaborn",

    "power bi",
    "tableau",
    "excel",

    "statistics",
    "data analysis",

    "flask",
    "django",
    "fastapi",

    "streamlit"
]


# ============================================================
# ROLE SKILLS
# ============================================================

ROLE_SKILLS = {

    "AI/ML Intern": [
        "python",
        "machine learning",
        "artificial intelligence",
        "pandas",
        "numpy",
        "scikit-learn",
        "statistics"
    ],

    "Software Developer Intern": [
        "c++",
        "python",
        "data structures",
        "algorithms",
        "oops",
        "git",
        "github"
    ],

    "Web Developer Intern": [
        "html",
        "css",
        "javascript",
        "react",
        "node.js",
        "sql",
        "git",
        "github"
    ],

    "Data Analyst Intern": [
        "python",
        "sql",
        "excel",
        "pandas",
        "numpy",
        "statistics",
        "data analysis"
    ],

    "Python Developer Intern": [
        "python",
        "sql",
        "flask",
        "django",
        "fastapi",
        "git"
    ],

    "Data Science Intern": [
        "python",
        "statistics",
        "pandas",
        "numpy",
        "scikit-learn",
        "sql",
        "data analysis"
    ]
}


# ============================================================
# INTERVIEW QUESTIONS
# ============================================================

INTERVIEW_QUESTIONS = {

    "AI/ML Intern": [
        "What is Machine Learning?",
        "What is the difference between supervised and unsupervised learning?",
        "What is overfitting?",
        "What is the difference between classification and regression?",
        "What is the purpose of train-test split?",
        "What is a confusion matrix?",
        "What is feature engineering?",
        "What is the difference between AI, ML and Deep Learning?"
    ],

    "Software Developer Intern": [
        "What is Object Oriented Programming?",
        "Explain inheritance and polymorphism.",
        "What is a linked list?",
        "What is the difference between stack and queue?",
        "What is binary search?",
        "What is time complexity?",
        "What is recursion?",
        "What is a pointer in C++?"
    ],

    "Web Developer Intern": [
        "What is HTML?",
        "What is the difference between HTML and CSS?",
        "What is JavaScript?",
        "What is responsive web design?",
        "What is DOM?",
        "What is React?",
        "What is an API?",
        "What is the difference between frontend and backend?"
    ],

    "Data Analyst Intern": [
        "What is data analysis?",
        "What is SQL?",
        "What is the difference between SQL and NoSQL?",
        "What is data cleaning?",
        "What is pandas?",
        "What is a data visualization?",
        "What is mean, median and mode?",
        "What is an outlier?"
    ],

    "Python Developer Intern": [
        "What are Python lists and tuples?",
        "What is a dictionary in Python?",
        "What is OOP in Python?",
        "What is exception handling?",
        "What is a module?",
        "What is an API?",
        "What is Flask?",
        "What is the difference between list and set?"
    ],

    "Data Science Intern": [
        "What is Data Science?",
        "What is the difference between Data Science and AI?",
        "What is pandas?",
        "What is NumPy?",
        "What is Machine Learning?",
        "What is data preprocessing?",
        "What is feature engineering?",
        "What is regression?"
    ]
}


# ============================================================
# ROADMAP
# ============================================================

ROADMAP = {

    "AI/ML Intern": [
        "Month 1: Python + NumPy + Pandas",
        "Month 1: Statistics fundamentals",
        "Month 2: Machine Learning fundamentals",
        "Month 2: Scikit-learn projects",
        "Month 3: Build 2 AI/ML projects",
        "Month 3: Practice ML interview questions"
    ],

    "Software Developer Intern": [
        "Month 1: C++ fundamentals",
        "Month 1: Arrays, Strings and Linked Lists",
        "Month 2: Stack, Queue, Trees and Recursion",
        "Month 2: Sorting and Searching",
        "Month 3: Advanced DSA",
        "Month 3: LeetCode problem solving"
    ],

    "Web Developer Intern": [
        "Month 1: HTML + CSS",
        "Month 1: JavaScript fundamentals",
        "Month 2: DOM + APIs",
        "Month 2: React fundamentals",
        "Month 3: Backend basics",
        "Month 3: Build a full-stack project"
    ],

    "Data Analyst Intern": [
        "Month 1: Excel",
        "Month 1: SQL fundamentals",
        "Month 2: Python + Pandas",
        "Month 2: Data visualization",
        "Month 3: Power BI",
        "Month 3: Build data analysis projects"
    ],

    "Python Developer Intern": [
        "Month 1: Python fundamentals",
        "Month 1: OOP",
        "Month 2: Flask / FastAPI",
        "Month 2: SQL + APIs",
        "Month 3: Backend project",
        "Month 3: Deploy project"
    ],

    "Data Science Intern": [
        "Month 1: Python + Pandas + NumPy",
        "Month 1: Statistics",
        "Month 2: Data preprocessing",
        "Month 2: Machine Learning",
        "Month 3: ML projects",
        "Month 3: Data Science interview preparation"
    ]
}


# ============================================================
# LOAD AI MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    return model


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_text_from_pdf(uploaded_file):

    pdf_bytes = uploaded_file.getvalue()

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    text = ""

    for page in document:
        text += page.get_text()

    document.close()

    return text


# ============================================================
# CLEAN TEXT
# ============================================================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# SKILL EXTRACTION
# ============================================================

def extract_skills(text):

    text = clean_text(text)

    detected_skills = []

    for skill in SKILLS:

        if skill.lower() in text:

            detected_skills.append(skill)

    return detected_skills


# ============================================================
# ATS SECTION ANALYSIS
# ============================================================

def analyze_sections(text):

    text_lower = text.lower()

    sections = {

        "Contact Information": [
            "email",
            "@",
            "phone",
            "linkedin",
            "github"
        ],

        "Education": [
            "education",
            "b.tech",
            "btech",
            "degree",
            "college",
            "university"
        ],

        "Skills": [
            "skills",
            "technical skills",
            "programming"
        ],

        "Projects": [
            "projects",
            "project"
        ],

        "Experience": [
            "experience",
            "internship",
            "intern"
        ],

        "Certifications": [
            "certification",
            "certificate"
        ]
    }

    result = {}

    for section, keywords in sections.items():

        found = False

        for keyword in keywords:

            if keyword in text_lower:

                found = True
                break

        result[section] = found

    return result


# ============================================================
# ATS SCORE
# ============================================================

def calculate_ats_score(text, skills, semantic_score):

    sections = analyze_sections(text)

    section_score = (
        sum(sections.values())
        / len(sections)
    ) * 100

    skill_score = min(
        len(skills) / 10 * 100,
        100
    )

    ats_score = (
        section_score * 0.30
        +
        skill_score * 0.30
        +
        semantic_score * 0.40
    )

    return round(ats_score)


# ============================================================
# SEMANTIC JOB MATCHING
# ============================================================

def calculate_job_matches(model, resume_text):

    resume_embedding = model.encode(
        [resume_text]
    )

    results = []

    for role, data in JOB_DATABASE.items():

        job_embedding = model.encode(
            [data["description"]]
        )

        similarity = cosine_similarity(
            resume_embedding,
            job_embedding
        )[0][0]

        score = round(
            float(similarity) * 100
        )

        results.append(
            (role, score)
        )

    results.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return results


# ============================================================
# CUSTOM JOB DESCRIPTION MATCH
# ============================================================

def calculate_custom_match(
    model,
    resume_text,
    job_description
):

    resume_embedding = model.encode(
        [resume_text]
    )

    job_embedding = model.encode(
        [job_description]
    )

    similarity = cosine_similarity(
        resume_embedding,
        job_embedding
    )[0][0]

    return round(
        float(similarity) * 100
    )


# ============================================================
# STRENGTHS AND WEAKNESSES
# ============================================================

def get_strengths_weaknesses(
    text,
    skills,
    best_role
):

    strengths = []
    weaknesses = []

    if len(skills) >= 5:

        strengths.append(
            "Good number of technical skills detected."
        )

    if "project" in text.lower():

        strengths.append(
            "Projects section is present."
        )

    if "internship" in text.lower():

        strengths.append(
            "Internship/experience information detected."
        )

    if "github" in text.lower():

        strengths.append(
            "GitHub profile detected."
        )

    if "linkedin" in text.lower():

        strengths.append(
            "LinkedIn profile detected."
        )

    required_skills = ROLE_SKILLS.get(
        best_role,
        []
    )

    missing = [
        skill
        for skill in required_skills
        if skill not in skills
    ]

    if missing:

        weaknesses.append(
            "Missing important skills: "
            + ", ".join(missing[:5])
        )

    if "project" not in text.lower():

        weaknesses.append(
            "Add at least 2-3 technical projects."
        )

    if "experience" not in text.lower() and \
       "internship" not in text.lower():

        weaknesses.append(
            "Add internship, training or practical experience."
        )

    if "github" not in text.lower():

        weaknesses.append(
            "Add your GitHub profile."
        )

    return strengths, weaknesses


# ============================================================
# SKILL GAP
# ============================================================

def get_skill_gap(
    detected_skills,
    best_role
):

    required = ROLE_SKILLS.get(
        best_role,
        []
    )

    missing = [
        skill
        for skill in required
        if skill not in detected_skills
    ]

    return missing


# ============================================================
# REPORT GENERATOR
# ============================================================

def generate_report(
    filename,
    ats_score,
    semantic_score,
    best_role,
    skills,
    missing_skills,
    strengths,
    weaknesses
):

    report = StringIO()

    report.write(
        "AI RESUME INTELLIGENCE REPORT\n"
    )

    report.write(
        "=" * 50 + "\n\n"
    )

    report.write(
        f"Resume: {filename}\n"
    )

    report.write(
        f"Estimated ATS Score: {ats_score}%\n"
    )

    report.write(
        f"Semantic Match: {semantic_score}%\n"
    )

    report.write(
        f"Recommended Role: {best_role}\n\n"
    )

    report.write(
        "DETECTED SKILLS\n"
    )

    report.write(
        "-" * 30 + "\n"
    )

    for skill in skills:

        report.write(
            f"- {skill}\n"
        )

    report.write("\n")

    report.write(
        "SKILL GAP\n"
    )

    report.write(
        "-" * 30 + "\n"
    )

    for skill in missing_skills:

        report.write(
            f"- {skill}\n"
        )

    report.write("\n")

    report.write(
        "STRENGTHS\n"
    )

    report.write(
        "-" * 30 + "\n"
    )

    for item in strengths:

        report.write(
            f"- {item}\n"
        )

    report.write("\n")

    report.write(
        "WEAKNESSES\n"
    )

    report.write(
        "-" * 30 + "\n"
    )

    for item in weaknesses:

        report.write(
            f"- {item}\n"
        )

    return report.getvalue()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Resume Analyzer")

st.sidebar.info(
    """
This project analyzes your resume using:

• NLP
• Semantic Similarity
• Skill Extraction
• ATS-style Analysis
• Job Matching
• Career Recommendation
"""
)

st.sidebar.markdown(
    "**Project:** AI Resume Intelligence"
)

st.sidebar.markdown(
    "**Student:** Siddhartha Gangwar"
)

st.sidebar.markdown(
    "**Branch:** B.Tech AI/ML"
)


# ============================================================
# RESUME UPLOAD
# ============================================================

st.header("📤 Upload Resume")

uploaded_file = st.file_uploader(
    "Upload your Resume PDF",
    type=["pdf"]
)


# ============================================================
# CUSTOM JOB DESCRIPTION
# ============================================================

st.header("🎯 Optional Job Description")

job_description = st.text_area(
    "Paste a Job Description here if you want direct resume-vs-job matching:",
    height=180,
    placeholder=(
        "Example: We are looking for a Python developer "
        "with knowledge of SQL, APIs, Git and Flask..."
    )
)


# ============================================================
# ANALYZE
# ============================================================

if uploaded_file is not None:

    st.success(
        f"Resume uploaded: {uploaded_file.name}"
    )

    if st.button(
        "🚀 ANALYZE RESUME",
        type="primary"
    ):

        with st.spinner(
            "Analyzing your resume..."
        ):

            # ----------------------------------------------
            # EXTRACT TEXT
            # ----------------------------------------------

            resume_text = extract_text_from_pdf(
                uploaded_file
            )

            if not resume_text.strip():

                st.error(
                    "No readable text was found in this PDF."
                )

                st.warning(
                    "Your PDF may be scanned/image-based. "
                    "Use a text-based PDF or add OCR."
                )

                st.stop()

            # ----------------------------------------------
            # LOAD MODEL
            # ----------------------------------------------

            model = load_model()

            # ----------------------------------------------
            # SKILLS
            # ----------------------------------------------

            detected_skills = extract_skills(
                resume_text
            )

            # ----------------------------------------------
            # JOB MATCHING
            # ----------------------------------------------

            job_matches = calculate_job_matches(
                model,
                resume_text
            )

            best_role = job_matches[0][0]
            semantic_score = job_matches[0][1]

            # ----------------------------------------------
            # CUSTOM JOB MATCH
            # ----------------------------------------------

            custom_score = None

            if job_description.strip():

                custom_score = calculate_custom_match(
                    model,
                    resume_text,
                    job_description
                )

            # ----------------------------------------------
            # ATS SCORE
            # ----------------------------------------------

            ats_score = calculate_ats_score(
                resume_text,
                detected_skills,
                semantic_score
            )

            # ----------------------------------------------
            # STRENGTHS / WEAKNESSES
            # ----------------------------------------------

            strengths, weaknesses = (
                get_strengths_weaknesses(
                    resume_text,
                    detected_skills,
                    best_role
                )
            )

            # ----------------------------------------------
            # SKILL GAP
            # ----------------------------------------------

            missing_skills = get_skill_gap(
                detected_skills,
                best_role
            )


        # ====================================================
        # RESULTS
        # ====================================================

        st.divider()

        st.header(
            "📊 Resume Analysis Dashboard"
        )


        # ====================================================
        # SCORE CARDS
        # ====================================================

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Estimated ATS Score",
                f"{ats_score}%"
            )

        with col2:

            st.metric(
                "Best Semantic Match",
                f"{semantic_score}%"
            )

        with col3:

            st.metric(
                "Recommended Role",
                best_role
            )


        # ====================================================
        # CUSTOM MATCH
        # ====================================================

        if custom_score is not None:

            st.subheader(
                "🎯 Resume vs Custom Job Description"
            )

            st.metric(
                "Job Match Score",
                f"{custom_score}%"
            )

            st.progress(
                min(custom_score / 100, 1.0)
            )


        # ====================================================
        # DETECTED SKILLS
        # ====================================================

        st.subheader(
            "🧠 Detected Skills"
        )

        if detected_skills:

            cols = st.columns(4)

            for i, skill in enumerate(
                detected_skills
            ):

                with cols[i % 4]:

                    st.success(
                        f"✓ {skill}"
                    )

        else:

            st.warning(
                "No predefined skills were detected."
            )


        # ====================================================
        # SKILL GAP
        # ====================================================

        st.subheader(
            "📉 Skill Gap Analysis"
        )

        if missing_skills:

            for skill in missing_skills:

                st.warning(
                    f"→ Learn {skill}"
                )

        else:

            st.success(
                "Excellent! No major predefined skill gap detected."
            )


        # ====================================================
        # JOB RANKING
        # ====================================================

        st.subheader(
            "💼 Job Role Matching"
        )

        for role, score in job_matches:

            col1, col2 = st.columns(
                [3, 1]
            )

            with col1:

                st.write(
                    f"**{role}**"
                )

                st.progress(
                    min(score / 100, 1.0)
                )

            with col2:

                st.write(
                    f"**{score}%**"
                )


        # ====================================================
        # STRENGTHS
        # ====================================================

        st.subheader(
            "💪 Resume Strengths"
        )

        if strengths:

            for item in strengths:

                st.success(
                    f"✓ {item}"
                )

        else:

            st.info(
                "Add more projects, skills and practical experience."
            )


        # ====================================================
        # WEAKNESSES
        # ====================================================

        st.subheader(
            "⚠️ Resume Weaknesses"
        )

        if weaknesses:

            for item in weaknesses:

                st.warning(
                    f"→ {item}"
                )

        else:

            st.success(
                "No major weakness detected."
            )


        # ====================================================
        # INTERVIEW QUESTIONS
        # ====================================================

        st.subheader(
            "🎤 Interview Questions"
        )

        questions = INTERVIEW_QUESTIONS.get(
            best_role,
            []
        )

        for i, question in enumerate(
            questions,
            start=1
        ):

            with st.expander(
                f"Question {i}"
            ):

                st.write(
                    question
                )


        # ====================================================
        # 3 MONTH ROADMAP
        # ====================================================

        st.subheader(
            "🗺️ 3-Month Career Roadmap"
        )

        roadmap = ROADMAP.get(
            best_role,
            []
        )

        for item in roadmap:

            st.info(
                item
            )


        # ====================================================
        # RESUME TEXT PREVIEW
        # ====================================================

        with st.expander(
            "📄 View Extracted Resume Text"
        ):

            st.text(
                resume_text[:10000]
            )


        # ====================================================
        # DOWNLOAD REPORT
        # ====================================================

        report = generate_report(
            uploaded_file.name,
            ats_score,
            semantic_score,
            best_role,
            detected_skills,
            missing_skills,
            strengths,
            weaknesses
        )

        st.subheader(
            "📥 Download Report"
        )

        st.download_button(
            label="Download Resume Analysis Report",
            data=report,
            file_name="resume_analysis_report.txt",
            mime="text/plain"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI Resume Intelligence | B.Tech AI/ML Mini Project | "
    "Developed by Siddhartha Gangwar"
)