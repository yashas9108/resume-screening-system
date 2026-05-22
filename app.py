from flask import Flask, render_template, request
import PyPDF2
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

def extract_text(file):

    text = ""

    reader = PyPDF2.PdfReader(file)

    for page in reader.pages:
        text += page.extract_text()

    return text


def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z ]', '', text)

    return text


@app.route('/')
def home():

    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    job_description = request.form['jd']

    resume = request.files['resume']

    resume_text = extract_text(resume)

    job_description = clean_text(job_description)

    resume_text = clean_text(resume_text)

    documents = [job_description, resume_text]

    tfidf = TfidfVectorizer()

    matrix = tfidf.fit_transform(documents)

    score = cosine_similarity(matrix[0:1], matrix[1:2])

    percentage = round(score[0][0] * 100, 2)

    if percentage >= 80:
        status = "Highly Selected"

    elif percentage >= 60:
        status = "Selected"

    else:
        status = "Rejected"

    return render_template(
        'result.html',
        score=percentage,
        status=status
    )


if __name__ == '__main__':
    app.run(debug=True)