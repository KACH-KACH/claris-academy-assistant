"""
Claris Academy Teaching Assistant
AI-Powered Automation Prototype

Uses local ML models (scikit-learn, NLP) to power all features.
No external API key required.
"""

import json
import os
import random
import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from textblob import TextBlob

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_json(filename):
    with open(os.path.join(BASE_DIR, "data", filename), encoding="utf-8") as f:
        return json.load(f)

CEFR = load_json("cefr_descriptors.json")
PLACEMENT = load_json("placement_test.json")
TONE = load_json("tone_guide.json")
STUDENT_DATA_PATH = os.path.join(BASE_DIR, "data", "student_data.xlsx")

@st.cache_data
def load_student_data():
    df = pd.read_excel(STUDENT_DATA_PATH)
    df["course"] = df["course"].str.lower().replace("engmsih", "english")
    return df

# ---------------------------------------------------------------------------
# NLP Analysis Engine
# ---------------------------------------------------------------------------
class NLPAnalyzer:
    """Uses TextBlob for sentiment analysis and keyword extraction."""

    POSITIVE_KEYWORDS = [
        "strong", "excellent", "great", "good", "impressive", "confident",
        "participative", "active", "motivated", "creative", "fluent",
        "improved", "consistent", "engaged", "enthusiastic", "progress",
        "growing", "developing", "retention", "accurate", "clear"
    ]
    NEGATIVE_KEYWORDS = [
        "needs", "struggles", "weak", "improve", "difficulty", "lacks",
        "inconsistent", "shy", "hesitant", "errors", "confused",
        "absent", "behind", "slow", "limited", "avoid", "reluctant",
        "work on", "missing", "poor"
    ]
    SKILL_AREAS = {
        "speaking": ["speaking", "pronunciation", "oral", "conversation", "fluency", "talk", "discuss"],
        "writing": ["writing", "essay", "composition", "grammar", "spelling", "written"],
        "reading": ["reading", "comprehension", "text", "vocabulary", "retention"],
        "listening": ["listening", "audio", "understand", "comprehension"],
        "grammar": ["grammar", "tense", "conjugation", "syntax", "structure", "verb", "noun"],
        "vocabulary": ["vocabulary", "words", "lexical", "expressions", "terminology"],
        "participation": ["participation", "participative", "engaged", "group", "class", "active", "discussion"],
    }

    @staticmethod
    def analyze_sentiment(text):
        blob = TextBlob(text)
        return blob.sentiment.polarity, blob.sentiment.subjectivity

    @staticmethod
    def extract_observations(text):
        lines = [l.strip().lstrip("-•*").strip() for l in text.strip().split("\n") if l.strip()]
        strengths = []
        growth_areas = []
        for line in lines:
            polarity, _ = NLPAnalyzer.analyze_sentiment(line)
            lower = line.lower()
            neg_match = any(kw in lower for kw in NLPAnalyzer.NEGATIVE_KEYWORDS)
            pos_match = any(kw in lower for kw in NLPAnalyzer.POSITIVE_KEYWORDS)
            if neg_match and not pos_match:
                growth_areas.append(line)
            elif polarity < -0.1 and not pos_match:
                growth_areas.append(line)
            else:
                strengths.append(line)
        return strengths, growth_areas

    @staticmethod
    def detect_skill_areas(text):
        lower = text.lower()
        detected = []
        for skill, keywords in NLPAnalyzer.SKILL_AREAS.items():
            if any(kw in lower for kw in keywords):
                detected.append(skill)
        return detected

    @staticmethod
    def generate_recommendation(skill_areas, level, growth_areas):
        recs = []
        level_idx = ["A1", "A2", "B1", "B2", "C1", "C2"].index(level)
        if "grammar" in skill_areas or any("grammar" in g.lower() or "tense" in g.lower() for g in growth_areas):
            if level_idx <= 2:
                recs.append("Practice grammar exercises focusing on verb forms using workbook chapters aligned with the current level")
            else:
                recs.append("Focus on advanced grammatical structures through authentic text analysis and guided writing tasks")
        if "speaking" in skill_areas or any("speak" in g.lower() or "oral" in g.lower() for g in growth_areas):
            recs.append("Increase speaking practice through regular conversation partner sessions and oral presentations")
        if "vocabulary" in skill_areas:
            recs.append("Build vocabulary through spaced repetition flashcards and contextual reading exercises")
        if "writing" in skill_areas:
            recs.append("Develop writing skills through structured journal entries and peer review sessions")
        if not recs:
            if level_idx <= 1:
                recs.append("Continue building foundational skills through daily practice with interactive exercises")
            elif level_idx <= 3:
                recs.append("Expand language skills through immersive activities such as media consumption and conversation clubs")
            else:
                recs.append("Refine advanced skills through academic writing, debate practice, and authentic material analysis")
        return recs

# ---------------------------------------------------------------------------
# ML-Powered Retention Risk Model
# ---------------------------------------------------------------------------
class RetentionModel:
    """Trains a real ML model on student data to predict churn risk."""

    def __init__(self):
        self.model = None
        self.feature_importances = None
        self.accuracy = None
        self.label_encoder = LabelEncoder()

    def _create_labels(self, df):
        """Create risk labels from multiple signals (used as training target)."""
        risk_scores = []
        for _, row in df.iterrows():
            score = 0
            if row["attendance_%"] < 50: score += 3
            elif row["attendance_%"] < 70: score += 2
            elif row["attendance_%"] < 80: score += 1
            if row["weeks_since_last_login"] >= 4: score += 3
            elif row["weeks_since_last_login"] >= 2: score += 2
            elif row["weeks_since_last_login"] >= 1: score += 1
            score += min(row["missed_payments"], 3)
            if row["satisfaction_score"] < 2.5: score += 2
            elif row["satisfaction_score"] < 3.5: score += 1
            if score >= 6:
                risk_scores.append("High")
            elif score >= 3:
                risk_scores.append("Medium")
            else:
                risk_scores.append("Low")
        return risk_scores

    def _engineer_features(self, df):
        """Create ML features from raw data."""
        features = pd.DataFrame()
        features["attendance"] = df["attendance_%"] / 100
        features["weeks_inactive"] = df["weeks_since_last_login"]
        features["missed_payments"] = df["missed_payments"]
        features["satisfaction"] = df["satisfaction_score"] / 5
        features["months_enrolled"] = df["months_enrolled"]
        # Engineered features
        features["engagement_score"] = (features["attendance"] * 0.4 +
                                         features["satisfaction"] * 0.3 +
                                         (1 - features["weeks_inactive"] / 6) * 0.3)
        features["payment_risk"] = features["missed_payments"] / (features["months_enrolled"] + 1)
        features["loyalty_factor"] = features["months_enrolled"] * features["satisfaction"]
        features["activity_drop"] = features["weeks_inactive"] * (1 - features["attendance"])
        return features

    def train(self, df):
        """Train the ML model and return performance metrics."""
        labels = self._create_labels(df)
        features = self._engineer_features(df)
        y = self.label_encoder.fit_transform(labels)

        self.model = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, random_state=42, learning_rate=0.1
        )
        self.model.fit(features, y)

        # Cross-validation with small dataset
        cv_scores = cross_val_score(self.model, features, y, cv=min(5, len(df)), scoring="accuracy")
        self.accuracy = cv_scores.mean()
        self.feature_importances = dict(zip(features.columns, self.model.feature_importances_))
        return self.accuracy

    def predict(self, df):
        """Predict risk levels and probabilities for each student."""
        features = self._engineer_features(df)
        predictions = self.model.predict(features)
        probabilities = self.model.predict_proba(features)
        labels = self.label_encoder.inverse_transform(predictions)
        # Get probability of being "High" risk
        high_idx = list(self.label_encoder.classes_).index("High") if "High" in self.label_encoder.classes_ else 0
        risk_confidence = probabilities[:, high_idx]
        return labels, risk_confidence, probabilities

    def get_risk_factors(self, row):
        """Explain which factors contribute most to a student's risk."""
        factors = []
        if row["attendance_%"] < 60:
            factors.append(("Very low attendance", "critical"))
        elif row["attendance_%"] < 75:
            factors.append(("Below-average attendance", "warning"))
        if row["weeks_since_last_login"] >= 4:
            factors.append(("Extended inactivity", "critical"))
        elif row["weeks_since_last_login"] >= 2:
            factors.append(("Recent inactivity", "warning"))
        if row["missed_payments"] >= 2:
            factors.append(("Multiple missed payments", "critical"))
        elif row["missed_payments"] >= 1:
            factors.append(("Payment concern", "warning"))
        if row["satisfaction_score"] < 2.5:
            factors.append(("Low satisfaction", "critical"))
        elif row["satisfaction_score"] < 3.5:
            factors.append(("Moderate satisfaction", "warning"))
        if row["months_enrolled"] <= 3 and row["attendance_%"] < 70:
            factors.append(("New student with low engagement", "warning"))
        return factors

# ---------------------------------------------------------------------------
# AI Report Generator
# ---------------------------------------------------------------------------
class ReportGenerator:
    """Generates reports using NLP analysis + intelligent templates."""

    OPENINGS = {
        "high_attend": [
            "We are delighted to share an update on {name}'s excellent progress in the {course} program at Claris Academy.",
            "It is a pleasure to report on {name}'s outstanding dedication to their {course} studies at Claris Academy.",
            "{name} continues to demonstrate remarkable commitment to the {course} program at Claris Academy.",
        ],
        "mid_attend": [
            "We are pleased to provide an update on {name}'s progress in the {course} program at Claris Academy.",
            "{name} is making steady progress in the {course} program at Claris Academy.",
        ],
        "low_attend": [
            "We would like to share an update on {name}'s journey in the {course} program at Claris Academy.",
            "We are writing to provide feedback on {name}'s experience in the {course} program at Claris Academy.",
        ],
    }

    STRENGTH_PHRASES = [
        "{name} has shown notable progress in {area}, demonstrating {adj} skills that reflect genuine effort and engagement.",
        "A clear strength is {name}'s {area} ability, which has shown {adj} development this term.",
        "We are particularly impressed by {name}'s {area} skills, which continue to show {adj} improvement.",
        "{name} demonstrates {adj} capability in {area}, which is an encouraging sign of growth.",
    ]

    GROWTH_PHRASES = [
        "To continue progressing toward the next level, we encourage {name} to focus on {area}.",
        "An area for continued development is {area}, where targeted practice will yield strong results.",
        "With additional attention to {area}, {name} will be well-positioned to advance further.",
    ]

    CLOSINGS = [
        "Overall, {name} is making meaningful progress at the {level} level. We look forward to seeing continued growth and are confident in {name}'s potential. Keep up the great work!",
        "We are encouraged by {name}'s development at the {level} level and believe that with continued dedication, even greater achievements lie ahead. Well done!",
        "{name} should be proud of the progress made at the {level} level. We are excited about what the next term will bring and remain committed to supporting {name}'s learning journey.",
    ]

    POS_ADJECTIVES = ["impressive", "commendable", "consistent", "encouraging", "strong", "excellent"]
    GROWTH_ADJECTIVES = ["developing", "emerging", "building", "progressing"]

    @staticmethod
    def generate(name, course, level, attendance, observations):
        nlp = NLPAnalyzer()
        strengths, growth_areas = nlp.extract_observations(observations)
        skill_areas = nlp.detect_skill_areas(observations)
        overall_sentiment, _ = nlp.analyze_sentiment(observations)

        # Opening based on attendance
        if attendance >= 85:
            opening = random.choice(ReportGenerator.OPENINGS["high_attend"])
            att_note = f"With an outstanding {attendance}% attendance rate, {name} demonstrates excellent dedication to their studies."
        elif attendance >= 65:
            opening = random.choice(ReportGenerator.OPENINGS["mid_attend"])
            att_note = f"With a {attendance}% attendance rate, {name} shows solid commitment to the program."
        else:
            opening = random.choice(ReportGenerator.OPENINGS["low_attend"])
            att_note = f"We note that {name}'s current attendance is at {attendance}%. Consistent attendance is one of the strongest predictors of language learning success, and we encourage greater regularity."

        opening = opening.format(name=name, course=course)

        # Strengths
        strength_text = ""
        if strengths:
            for i, s in enumerate(strengths[:2]):
                phrase = random.choice(ReportGenerator.STRENGTH_PHRASES)
                adj = random.choice(ReportGenerator.POS_ADJECTIVES)
                strength_text += phrase.format(name=name, area=s.lower().rstrip("."), adj=adj) + " "

        # Growth areas
        growth_text = ""
        if growth_areas:
            for g in growth_areas[:1]:
                phrase = random.choice(ReportGenerator.GROWTH_PHRASES)
                growth_text += phrase.format(name=name, area=g.lower().rstrip(".")) + " "

        # Recommendations from NLP
        recommendations = nlp.generate_recommendation(skill_areas, level, growth_areas)
        rec_text = "**Next Steps:** " + "; ".join(recommendations[:2]) + "."

        # Closing
        closing = random.choice(ReportGenerator.CLOSINGS).format(name=name, level=level)

        report = f"**Progress Report — {name}**\n"
        report += f"*{course} | Level {level} ({CEFR[level]['level']})*\n\n"
        report += opening + " " + att_note + "\n\n"
        if strength_text:
            report += "**Strengths:** " + strength_text.strip() + "\n\n"
        if growth_text:
            report += "**Areas for Development:** " + growth_text.strip() + "\n\n"
        report += rec_text + "\n\n"
        report += closing
        return report

# ---------------------------------------------------------------------------
# AI Lesson Plan Generator
# ---------------------------------------------------------------------------
class LessonPlanGenerator:
    """Generates contextual lesson plans based on CEFR level and topic analysis."""

    ACTIVITY_BANK = {
        "beginner": {
            "warmup": [
                "**Picture Prompt:** Show 3-4 images related to *{topic}*. Ask students: \"What do you see?\" Elicit vocabulary and write responses on the board.",
                "**Vocabulary Race:** Display 6-8 key words. Students match words to pictures in pairs. First pair to finish reads aloud.",
                "**Total Physical Response (TPR):** Teacher says vocabulary words; students act them out physically. Builds muscle memory for new language.",
            ],
            "main": [
                "**Teacher Presentation (10 min):** Model key structures using visual aids. Introduce 8-10 vocabulary items with flashcards. Write model sentences on the board.\n"
                "   **Guided Practice (10 min):** Students complete a gap-fill worksheet using target vocabulary. Teacher circulates and provides individual support.\n"
                "   **Pair Drill (10 min):** Students practice a dialogue template related to *{topic}*. Swap partners twice for repetition and confidence building.",
                "**Listen & Repeat (10 min):** Play audio of a simple dialogue about *{topic}*. Students listen twice, then repeat key phrases. Focus on pronunciation.\n"
                "   **Vocabulary Building (10 min):** Interactive whiteboard activity — categorize new words by theme. Students copy into vocabulary notebooks.\n"
                "   **Structured Dialogue (10 min):** Provide a dialogue frame. Students fill in personalized answers and practice with a partner.",
            ],
            "practice": [
                "**Role-Play (10 min):** Students act out a simple scenario related to *{topic}* using the provided dialogue frame. Teacher assists where needed.\n"
                "   **Class Performance (5 min):** 2-3 volunteer pairs perform their role-play. Class gives positive feedback using target language.",
                "**Board Game / Card Activity (10 min):** In groups of 3-4, students play a board game where each square requires using a target phrase about *{topic}*.\n"
                "   **Gallery Walk (5 min):** Groups display their completed work. Students walk around and read/listen to other groups' output.",
            ],
        },
        "intermediate": {
            "warmup": [
                "**Discussion Starter:** In pairs, students share what they already know about *{topic}*. Collect 2-3 ideas per pair on the board to create a class mind map.",
                "**Opinion Poll:** Present 3 statements about *{topic}*. Students move to \"Agree\" or \"Disagree\" corners and briefly justify their position.",
                "**News Headline Prediction:** Show a real headline related to *{topic}*. Students predict what the article is about, then share predictions.",
            ],
            "main": [
                "**Input Phase (10 min):** Read/listen to an authentic text about *{topic}*. Students answer 4-5 comprehension questions. Check answers as a class.\n"
                "   **Language Focus (10 min):** Highlight target grammar and vocabulary from the text. Students identify patterns and complete guided exercises.\n"
                "   **Controlled Practice (10 min):** In pairs, students create sentences or short paragraphs using the target language. Teacher monitors and provides corrective feedback.",
                "**Jigsaw Reading (10 min):** Divide an article about *{topic}* into 3 sections. Each group reads one section and summarizes it.\n"
                "   **Expert Groups (10 min):** Regroup so each new group has one member from each section. Students teach their section to the group.\n"
                "   **Synthesis Task (10 min):** Together, groups answer comprehension questions that require understanding all sections.",
            ],
            "practice": [
                "**Information Gap (8 min):** Student A and Student B each have partial information about *{topic}*. They must communicate to complete the full picture.\n"
                "   **Class Survey (7 min):** Students circulate, asking classmates questions about the topic. Record responses and report findings.",
                "**Debate Preparation (8 min):** Two teams prepare arguments for and against a statement about *{topic}* using target language.\n"
                "   **Mini Debate (7 min):** Teams present their arguments. Class votes on the most convincing side.",
            ],
        },
        "advanced": {
            "warmup": [
                "**Critical Thinking Starter:** Present a provocative quote or statistic about *{topic}*. Students discuss implications in pairs, then share with the class.",
                "**Vocabulary Activation:** In small groups, brainstorm advanced vocabulary, collocations, and idiomatic expressions related to *{topic}*. Share and compile a class list.",
                "**Case Study Preview:** Present a brief real-world scenario related to *{topic}*. Students identify the key issues and predict possible outcomes.",
            ],
            "main": [
                "**Authentic Input Analysis (10 min):** Students engage with an authentic text/audio on *{topic}*. Analyze argument structure, tone, and persuasive techniques.\n"
                "   **Language Workshop (10 min):** Examine nuanced language use — collocations, discourse markers, hedging language. Students note useful expressions.\n"
                "   **Structured Output (10 min):** In groups of 3, prepare a position statement or critical response using academic register and the target language.",
                "**Seminar-Style Discussion (10 min):** Teacher presents a complex aspect of *{topic}*. Students take notes and formulate questions.\n"
                "   **Peer Teaching (10 min):** Each student becomes an \"expert\" on one sub-topic and teaches it to a small group using presentation skills.\n"
                "   **Synthesis Writing (10 min):** Students write a paragraph integrating ideas from the discussion, using formal register and cited evidence.",
            ],
            "practice": [
                "**Socratic Discussion (10 min):** Open-ended discussion where students build on each other's ideas about *{topic}*. Focus on discourse management.\n"
                "   **Written Reflection (5 min):** Students write a concise paragraph summarizing their position and key takeaways using target language.",
                "**Presentation Preparation (10 min):** In pairs, prepare a 2-minute presentation on an aspect of *{topic}* using academic language and persuasive techniques.\n"
                "   **Peer Presentations & Feedback (5 min):** Each pair presents to another pair. Listeners provide structured feedback on language use and content.",
            ],
        },
    }

    @staticmethod
    def generate(language, level, topic, extras=""):
        level_idx = ["A1", "A2", "B1", "B2", "C1", "C2"].index(level)
        if level_idx <= 1:
            tier = "beginner"
        elif level_idx <= 3:
            tier = "intermediate"
        else:
            tier = "advanced"

        level_desc = CEFR[level]["description"]
        activities = LessonPlanGenerator.ACTIVITY_BANK[tier]

        # NLP: analyze topic to customize objectives
        topic_blob = TextBlob(topic)
        topic_nouns = [w for w, tag in topic_blob.tags if tag.startswith("NN")]
        topic_keywords = topic_nouns if topic_nouns else topic.split()[:3]

        plan = f"# Lesson Plan: {topic}\n"
        plan += f"**Language:** {language} | **Level:** {level} ({level_desc}) | **Duration:** 60 minutes\n\n"
        if extras:
            plan += f"**Special Focus:** {extras}\n\n"
        plan += "---\n\n"

        # Learning Objectives
        plan += "## Learning Objectives\n"
        plan += "By the end of this lesson, students will be able to:\n"
        if tier == "beginner":
            plan += f"1. Identify and use 8-10 key vocabulary items related to *{topic}*\n"
            plan += f"2. Produce simple sentences about *{topic}* using the target structures\n"
            plan += f"3. Participate in a guided dialogue about *{topic}* with a partner\n\n"
        elif tier == "intermediate":
            plan += f"1. Understand and discuss the main ideas of a text about *{topic}*\n"
            plan += f"2. Use target grammar and vocabulary to express opinions on *{topic}*\n"
            plan += f"3. Interact fluently in pair/group activities about *{topic}*\n\n"
        else:
            plan += f"1. Analyze and evaluate complex ideas related to *{topic}*\n"
            plan += f"2. Use advanced vocabulary, collocations, and discourse markers in discussion\n"
            plan += f"3. Produce a structured written or spoken response demonstrating critical thinking\n\n"

        # Materials
        plan += "## Materials Needed\n"
        plan += "- Whiteboard and markers\n"
        plan += "- Printed handouts with key vocabulary and exercises (1 per student)\n"
        if tier == "beginner":
            plan += "- Flashcards or picture cards for vocabulary introduction\n"
            plan += "- Dialogue frame template for pair work\n"
        elif tier == "intermediate":
            plan += f"- Authentic text or audio excerpt about *{topic}*\n"
            plan += "- Discussion prompt cards for group activities\n"
        else:
            plan += f"- Authentic article, video clip, or podcast about *{topic}*\n"
            plan += "- Academic vocabulary reference sheet\n"
        plan += "- Projector/screen for visual aids\n\n"
        plan += "---\n\n"

        # Sections with randomly selected activities for variety
        warmup = random.choice(activities["warmup"]).format(topic=topic)
        main = random.choice(activities["main"]).format(topic=topic)
        practice = random.choice(activities["practice"]).format(topic=topic)

        plan += f"## Warm-Up (10 minutes)\n**Goal:** Activate prior knowledge and build interest in *{topic}*.\n\n{warmup}\n\n"
        plan += f"## Main Activity (30 minutes)\n**Goal:** Present and practice core language related to *{topic}*.\n\n{main}\n\n"
        plan += f"## Practice (15 minutes)\n**Goal:** Apply learning in a communicative, student-centered activity.\n\n{practice}\n\n"

        plan += "## Wrap-Up (5 minutes)\n"
        plan += "1. **Quick Review (2 min):** Elicit key vocabulary and structures from students. Write on the board as a class summary.\n"
        plan += "2. **Exit Ticket (2 min):** Each student writes: one thing I learned today + one question I still have.\n"
        plan += "3. **Preview (1 min):** Briefly introduce next lesson's topic to maintain motivation and anticipation.\n\n"

        plan += "---\n"
        plan += f"*AI-generated lesson plan for {language} {level} | Claris Academy Teaching Assistant*"
        return plan

# ---------------------------------------------------------------------------
# AI Intervention Generator
# ---------------------------------------------------------------------------
class InterventionGenerator:
    """Generates personalized intervention plans based on student risk profile."""

    @staticmethod
    def generate(student, risk_factors):
        sid = student["student_id"]
        course = student["course"].title()
        level = student["level"]
        attendance = student["attendance_%"]
        weeks_inactive = student["weeks_since_last_login"]
        missed_pay = student["missed_payments"]
        satisfaction = student["satisfaction_score"]
        months = student["months_enrolled"]
        risk = student["risk_level"]

        plan = f"## AI-Generated Intervention Plan for {sid}\n"
        plan += f"**Risk Level: {risk}** | {course} ({level}) | Enrolled {months} months\n\n"

        # Show risk factors
        if risk_factors:
            plan += "### Identified Risk Factors\n"
            for factor, severity in risk_factors:
                icon = "🔴" if severity == "critical" else "🟡"
                plan += f"- {icon} {factor}\n"
            plan += "\n"

        plan += "### Recommended Actions\n\n"
        step = 1

        # Outreach
        if weeks_inactive >= 3:
            plan += f"**Step {step} — Immediate Personal Outreach (Within 48 Hours)**\n"
            plan += f"The student has been inactive for {weeks_inactive} weeks. The course coordinator should make a personal "
            plan += f"phone call (not email). Express genuine concern, ask about obstacles, and listen actively. "
            plan += f"Avoid a sales-oriented tone — focus on understanding and support.\n\n"
        else:
            plan += f"**Step {step} — Proactive Teacher Check-In (This Week)**\n"
            plan += f"The {course} teacher should have a brief one-on-one conversation after the next class. "
            plan += f"Ask how the student is finding the {level} level, whether the pace feels right, and what "
            plan += f"could improve their experience.\n\n"
        step += 1

        # Attendance intervention
        if attendance < 60:
            plan += f"**Step {step} — Attendance Recovery Program**\n"
            plan += f"Attendance is critically low at {attendance}%. Offer flexible options:\n"
            plan += f"- Switch to a different time slot that may better fit their schedule\n"
            plan += f"- Provide recorded lessons or materials for missed sessions\n"
            plan += f"- Set a short-term goal (attend 3 of the next 4 sessions) with a small incentive\n"
            plan += f"- Assign a study buddy for accountability and social connection\n\n"
            step += 1
        elif attendance < 80:
            plan += f"**Step {step} — Attendance Support**\n"
            plan += f"Attendance at {attendance}% is below target. Offer:\n"
            plan += f"- Review of available class times for a better fit\n"
            plan += f"- Weekly reminder system via SMS or app notification\n"
            plan += f"- Study buddy pairing to increase motivation\n\n"
            step += 1

        # Financial
        if missed_pay >= 2:
            plan += f"**Step {step} — Financial Support Meeting**\n"
            plan += f"With {missed_pay} missed payments, the admin team should have a private, empathetic conversation:\n"
            plan += f"- Offer a flexible payment plan (split remaining balance into smaller installments)\n"
            plan += f"- Inform about available scholarships or continuing-student discounts\n"
            plan += f"- Ensure the discussion is private, respectful, and solution-oriented\n\n"
            step += 1
        elif missed_pay == 1:
            plan += f"**Step {step} — Payment Follow-Up**\n"
            plan += f"Send a friendly payment reminder. Confirm the preferred payment method is still active and "
            plan += f"mention automatic payment options to prevent future issues.\n\n"
            step += 1

        # Satisfaction / engagement
        if satisfaction < 3.0:
            plan += f"**Step {step} — Satisfaction Investigation**\n"
            plan += f"Satisfaction score ({satisfaction}/5) is concerning. Take action:\n"
            plan += f"- Conduct a 5-minute feedback interview to identify specific concerns\n"
            plan += f"- Re-assess whether the {level} level placement is correct\n"
            plan += f"- Invite to a conversation club, workshop, or cultural event to reignite interest\n"
            plan += f"- If the issue involves a specific teacher/class dynamic, explore a group transfer\n\n"
            step += 1
        elif satisfaction < 4.0:
            plan += f"**Step {step} — Engagement Boost**\n"
            plan += f"Satisfaction ({satisfaction}/5) has room for improvement:\n"
            plan += f"- Invite to upcoming school events or social activities\n"
            plan += f"- Provide extra resources aligned with personal interests\n"
            plan += f"- Consider peer mentoring with a more advanced student\n\n"
            step += 1

        # New student specific
        if months <= 3 and attendance < 75:
            plan += f"**Step {step} — New Student Integration**\n"
            plan += f"As a relatively new student ({months} months), early disengagement is a strong churn predictor. "
            plan += f"Assign an onboarding buddy, schedule an orientation refresher, and ensure they feel welcomed "
            plan += f"by classmates and staff.\n\n"
            step += 1

        # Follow-up
        plan += f"**Step {step} — Structured Follow-Up (2 Weeks)**\n"
        plan += f"Schedule a follow-up for 2 weeks after initial intervention:\n"
        plan += f"- Review attendance and engagement metrics\n"
        plan += f"- Confirm any financial arrangements are on track\n"
        plan += f"- Celebrate positive changes to reinforce commitment\n"
        plan += f"- If no improvement, escalate to academic director for a personalized retention meeting\n\n"

        plan += "---\n*AI-generated intervention plan | Claris Academy Teaching Assistant*"
        return plan

# ---------------------------------------------------------------------------
# Placement justification generator
# ---------------------------------------------------------------------------
def generate_placement_justification(assigned_level, total_score, max_score, correct_by_level, total_by_level):
    level_desc = CEFR[assigned_level]["description"]
    pct = round(total_score / max_score * 100)

    strong_levels = []
    weak_levels = []
    for lvl in ["A1", "A2", "B1", "B2", "C1", "C2"]:
        if total_by_level.get(lvl, 0) > 0:
            ratio = correct_by_level[lvl] / total_by_level[lvl]
            if ratio >= 0.7:
                strong_levels.append(lvl)
            elif ratio < 0.4:
                weak_levels.append(lvl)

    # NLP: Determine student profile
    if pct >= 80:
        profile = "high-performing"
    elif pct >= 50:
        profile = "solid mid-range"
    else:
        profile = "developing"

    text = f"**Placement Justification — Level {assigned_level}**\n\n"
    text += f"Based on the placement test results (score: **{total_score}/{max_score}**, {pct}%), "
    text += f"this student is placed at **{assigned_level}** ({level_desc}).\n\n"

    text += "**Analysis:**\n"
    if strong_levels:
        text += f"- **Strengths:** Demonstrated solid competence at the {', '.join(strong_levels)} level(s), "
        text += "indicating a good foundation in these areas.\n"
    if weak_levels:
        text += f"- **Development Areas:** Performance on {', '.join(weak_levels)}-level questions suggests "
        text += "these areas need focused practice.\n"

    # Level-specific recommendations
    text += f"\n**Recommendation:** Enroll in the **{assigned_level} course**. "
    if assigned_level in ("A1", "A2"):
        text += "This course will build essential foundations in vocabulary, basic grammar, and everyday communication. "
        text += "Focus on building confidence through structured practice and repetition."
    elif assigned_level in ("B1", "B2"):
        text += "This course strengthens communication for real-world situations. "
        text += "The student should focus on expanding vocabulary range and improving grammatical accuracy."
    else:
        text += "This advanced course will refine already strong skills, focusing on nuance, "
        text += "academic/professional contexts, and near-native fluency."
    return text

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Claris Academy Teaching Assistant", page_icon="🎓", layout="wide")

st.title("🎓 Claris Academy Teaching Assistant")
st.caption("AI-powered automation using Machine Learning & NLP — no external API required.")

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown(
        "This prototype uses **local AI/ML** to automate key academy tasks:\n\n"
        "**AI Technologies Used:**\n"
        "- **NLP** (TextBlob) — Sentiment analysis of teacher observations\n"
        "- **ML** (Scikit-learn) — Gradient Boosting model for student retention prediction\n"
        "- **Feature Engineering** — Derived engagement, loyalty, and payment risk scores\n"
        "- **Smart Templates** — NLP-driven text generation for reports and plans\n\n"
        "Built with **Python**, **Streamlit**, **Scikit-learn**, and **TextBlob**.\n\n"
        "✅ **No API key required** — everything runs locally."
    )
    st.divider()
    st.subheader("CEFR Levels")
    for lvl, info in CEFR.items():
        st.markdown(f"**{lvl}** — {info['level']}")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📝 Progress Reports", "📚 Lesson Plans", "📊 Placement Scoring", "⚠️ Retention Risk (ML)"
])

# ── Tab 1: Progress Reports ──────────────────────────────────────────────
with tab1:
    st.header("AI Progress Report Generator")
    st.markdown("Uses **NLP sentiment analysis** to classify teacher observations into strengths and growth areas, "
                "then generates a professional report following the school's tone guide.")

    col1, col2 = st.columns(2)
    with col1:
        student_name = st.text_input("Student Name", placeholder="e.g. Maria López")
        course = st.selectbox("Course / Language", ["English", "Spanish", "German", "French"])
        level = st.selectbox("CEFR Level", ["A1", "A2", "B1", "B2", "C1", "C2"], key="pr_level")
    with col2:
        attendance = st.slider("Attendance %", 0, 100, 85)
        observations = st.text_area(
            "Teacher Observations (2-3 points)",
            placeholder="e.g.\n- Strong vocabulary retention\n- Needs work on past tense conjugation\n- Very participative in group discussions",
            height=150,
        )

    if st.button("Generate Progress Report", type="primary", key="gen_report"):
        if not student_name or not observations:
            st.warning("Please enter the student's name and at least one observation.")
        else:
            # Show NLP analysis
            with st.spinner("Running NLP analysis..."):
                strengths, growth = NLPAnalyzer.extract_observations(observations)
                overall_polarity, subjectivity = NLPAnalyzer.analyze_sentiment(observations)
                skills = NLPAnalyzer.detect_skill_areas(observations)

            with st.expander("🔍 NLP Analysis Details", expanded=True):
                acol1, acol2, acol3 = st.columns(3)
                acol1.metric("Sentiment Polarity", f"{overall_polarity:+.2f}", help="-1 (negative) to +1 (positive)")
                acol2.metric("Subjectivity", f"{subjectivity:.2f}", help="0 (factual) to 1 (opinion)")
                acol3.metric("Skill Areas Detected", len(skills))
                st.markdown(f"**Strengths identified:** {len(strengths)} | **Growth areas identified:** {len(growth)}")
                if skills:
                    st.markdown(f"**Skills mentioned:** {', '.join(skills)}")

            report = ReportGenerator.generate(student_name, course, level, attendance, observations)
            st.subheader("Generated Report")
            st.markdown(report)
            st.download_button("Download Report", report, file_name=f"report_{student_name.replace(' ', '_')}.txt")

# ── Tab 2: Lesson Plans ──────────────────────────────────────────────────
with tab2:
    st.header("AI Lesson Plan Generator")
    st.markdown("Generates a structured 60-minute lesson plan using **NLP topic analysis** and a bank of "
                "level-appropriate activities. Each generation produces a unique combination.")

    col1, col2 = st.columns(2)
    with col1:
        lp_language = st.selectbox("Language", ["English", "Spanish", "German", "French"], key="lp_lang")
        lp_level = st.selectbox("CEFR Level", ["A1", "A2", "B1", "B2", "C1", "C2"], key="lp_level")
    with col2:
        lp_topic = st.text_input("Lesson Topic", placeholder="e.g. Ordering food at a restaurant")
        lp_extras = st.text_input("Additional Requirements (optional)", placeholder="e.g. Focus on speaking, use role-play")

    if st.button("Generate Lesson Plan", type="primary", key="gen_lesson"):
        if not lp_topic:
            st.warning("Please enter a lesson topic.")
        else:
            with st.spinner("Analyzing topic and generating plan..."):
                # Show NLP analysis of topic
                topic_blob = TextBlob(lp_topic)
                topic_tags = topic_blob.tags

            with st.expander("🔍 Topic Analysis", expanded=False):
                st.markdown(f"**Detected keywords:** {', '.join(w for w, t in topic_tags if t.startswith('NN'))}")
                level_idx = ["A1", "A2", "B1", "B2", "C1", "C2"].index(lp_level)
                tier = "Beginner" if level_idx <= 1 else ("Intermediate" if level_idx <= 3 else "Advanced")
                st.markdown(f"**Activity tier:** {tier} (matched to {lp_level})")

            plan = LessonPlanGenerator.generate(lp_language, lp_level, lp_topic, lp_extras)
            st.subheader("Generated Lesson Plan")
            st.markdown(plan)
            st.download_button("Download Lesson Plan", plan, file_name=f"lesson_{lp_topic.replace(' ', '_')}.txt")

# ── Tab 3: Placement Scoring ─────────────────────────────────────────────
with tab3:
    st.header("Placement Test Scorer")
    st.markdown("Automatically scores placement tests and assigns CEFR levels with AI-generated justification.")

    scoring_mode = st.radio("Input Mode", ["Quick Entry (answer string)", "Detailed Entry (per question)"],
                            horizontal=True)

    def score_and_display(answers_list):
        answer_key = PLACEMENT["answer_key"]
        bands = PLACEMENT["test_info"]["scoring_bands"]
        sections = PLACEMENT["test_info"]["sections"]

        total_score = 0
        correct_by_level = {"A1": 0, "A2": 0, "B1": 0, "B2": 0, "C1": 0, "C2": 0}
        total_by_level = {"A1": 0, "A2": 0, "B1": 0, "B2": 0, "C1": 0, "C2": 0}

        for q_num in range(1, 51):
            q = answer_key[str(q_num)]
            student_ans = answers_list[q_num - 1]
            is_correct = student_ans == q["answer"]
            for sec in sections:
                start, end = sec["questions"].split("-")
                if int(start) <= q_num <= int(end):
                    points = sec["points_each"] if is_correct else 0
                    break
            total_score += points
            total_by_level[q["level"]] += 1
            if is_correct:
                correct_by_level[q["level"]] += 1

        assigned_level = "A1"
        for lvl, band in bands.items():
            if band["min"] <= total_score <= band["max"]:
                assigned_level = lvl
                break

        st.subheader(f"Result: {assigned_level} ({CEFR[assigned_level]['level']})")
        st.metric("Total Score", f"{total_score} / {PLACEMENT['test_info']['max_score']}")

        st.markdown("**Performance by Level:**")
        breakdown_data = {
            f"{lvl} questions": f"{correct_by_level[lvl]}/{total_by_level[lvl]}"
            for lvl in ["A1", "A2", "B1", "B2", "C1", "C2"]
            if total_by_level[lvl] > 0
        }
        cols = st.columns(len(breakdown_data))
        for i, (label, val) in enumerate(breakdown_data.items()):
            cols[i].metric(label, val)

        # Visual bar chart
        chart_data = pd.DataFrame({
            "Level": [lvl for lvl in ["A1", "A2", "B1", "B2", "C1", "C2"] if total_by_level[lvl] > 0],
            "Correct %": [
                round(correct_by_level[lvl] / total_by_level[lvl] * 100)
                for lvl in ["A1", "A2", "B1", "B2", "C1", "C2"]
                if total_by_level[lvl] > 0
            ],
        })
        st.bar_chart(chart_data.set_index("Level"))

        justification = generate_placement_justification(
            assigned_level, total_score, PLACEMENT["test_info"]["max_score"],
            correct_by_level, total_by_level
        )
        st.markdown(justification)

    if scoring_mode == "Quick Entry (answer string)":
        st.markdown("Enter all 50 answers as a comma-separated string (e.g. `B,A,C,B,A,...`)")
        answer_string = st.text_area(
            "Student Answers (50 answers, A/B/C)",
            placeholder="B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A,C,B,A",
            height=80,
        )
        if st.button("Score Test", type="primary", key="score_quick"):
            answers = [a.strip().upper() for a in answer_string.split(",") if a.strip()]
            if len(answers) != 50:
                st.warning(f"Expected 50 answers, got {len(answers)}. Please check your input.")
            else:
                score_and_display(answers)
    else:
        st.markdown("Select the student's answer for each question:")
        answers = {}
        for sec in PLACEMENT["test_info"]["sections"]:
            start, end = sec["questions"].split("-")
            st.markdown(f"**{sec['name']}** (Questions {sec['questions']}, {sec['points_each']} pts each)")
            cols = st.columns(5)
            for i, q_num in enumerate(range(int(start), int(end) + 1)):
                q_info = PLACEMENT["answer_key"][str(q_num)]
                with cols[i % 5]:
                    answers[q_num] = st.selectbox(
                        f"Q{q_num}: {q_info['topic']}",
                        ["—", "A", "B", "C"],
                        key=f"q_{q_num}",
                    )
        if st.button("Score Test", type="primary", key="score_detailed"):
            unanswered = [q for q, a in answers.items() if a == "—"]
            if unanswered:
                st.warning(f"Questions not answered: {', '.join(str(q) for q in unanswered)}. "
                           "Unanswered questions will be scored as incorrect.")
            answers_list = [answers.get(q, "—") for q in range(1, 51)]
            score_and_display(answers_list)

# ── Tab 4: ML-Powered Retention Risk ─────────────────────────────────────
with tab4:
    st.header("ML-Powered Student Retention Risk Dashboard")
    st.markdown("Uses a trained **Gradient Boosting Classifier** with engineered features to predict "
                "which students are most likely to leave. The model analyzes attendance patterns, "
                "engagement signals, financial indicators, and satisfaction data.")

    df = load_student_data()

    # Train the ML model
    model = RetentionModel()
    accuracy = model.train(df)
    predictions, risk_confidence, probabilities = model.predict(df)
    df["risk_level"] = predictions
    df["risk_confidence"] = risk_confidence

    # Model info
    with st.expander("🤖 ML Model Details", expanded=False):
        mcol1, mcol2 = st.columns(2)
        mcol1.metric("Model", "Gradient Boosting Classifier")
        mcol2.metric("Cross-Validation Accuracy", f"{accuracy:.0%}")

        st.markdown("**Feature Importances:**")
        fi = model.feature_importances
        fi_df = pd.DataFrame({
            "Feature": list(fi.keys()),
            "Importance": list(fi.values())
        }).sort_values("Importance", ascending=False)
        st.bar_chart(fi_df.set_index("Feature"))

        st.markdown("**Engineered Features:**\n"
                    "- `engagement_score` = 0.4 × attendance + 0.3 × satisfaction + 0.3 × activity\n"
                    "- `payment_risk` = missed_payments / (months_enrolled + 1)\n"
                    "- `loyalty_factor` = months_enrolled × satisfaction\n"
                    "- `activity_drop` = weeks_inactive × (1 - attendance)")

    # Summary metrics
    high = (df["risk_level"] == "High").sum()
    medium = (df["risk_level"] == "Medium").sum()
    low = (df["risk_level"] == "Low").sum()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Students", len(df))
    col2.metric("High Risk", high, delta=f"{high}" if high > 0 else None, delta_color="inverse")
    col3.metric("Medium Risk", medium)
    col4.metric("Low Risk", low)

    # Filter controls
    st.subheader("Filter Students")
    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        filter_risk = st.multiselect("Risk Level", ["High", "Medium", "Low"], default=["High", "Medium"])
    with fcol2:
        filter_course = st.multiselect("Course", sorted(df["course"].unique()), default=sorted(df["course"].unique()))
    with fcol3:
        filter_level = st.multiselect("CEFR Level", sorted(df["level"].unique()), default=sorted(df["level"].unique()))

    filtered = df[
        (df["risk_level"].isin(filter_risk)) &
        (df["course"].isin(filter_course)) &
        (df["level"].isin(filter_level))
    ].sort_values("risk_confidence", ascending=False)

    def color_risk(val):
        if val == "High":
            return "background-color: #ffcccc; color: #cc0000; font-weight: bold"
        elif val == "Medium":
            return "background-color: #fff3cd; color: #856404; font-weight: bold"
        return "background-color: #d4edda; color: #155724"

    display_df = filtered[["student_id", "course", "level", "attendance_%",
                           "weeks_since_last_login", "missed_payments",
                           "satisfaction_score", "months_enrolled",
                           "risk_confidence", "risk_level"]].copy()
    display_df["risk_confidence"] = (display_df["risk_confidence"] * 100).round(1)
    display_df.columns = ["ID", "Course", "Level", "Attendance %", "Weeks Inactive",
                          "Missed Payments", "Satisfaction", "Months Enrolled",
                          "ML Risk Score %", "Risk"]

    st.dataframe(
        display_df.style.applymap(color_risk, subset=["Risk"]),
        use_container_width=True,
        hide_index=True,
    )

    # Intervention
    st.subheader("AI Intervention Recommendation")
    student_ids = filtered["student_id"].tolist()
    if student_ids:
        selected_id = st.selectbox("Select a student", student_ids)
        if st.button("Generate Intervention Plan", type="primary", key="gen_intervention"):
            student = filtered[filtered["student_id"] == selected_id].iloc[0]
            risk_factors = model.get_risk_factors(student)
            intervention = InterventionGenerator.generate(student, risk_factors)
            st.markdown(intervention)
    else:
        st.info("No students match the current filters.")

# Footer
st.divider()
st.caption("Claris Academy Teaching Assistant v1.0 | AI-powered with Scikit-learn & NLP | No API key required")
