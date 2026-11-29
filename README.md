FAQ Chatbot – NLP Based Question Answering System

1. Project Overview

The FAQ Chatbot is a Python-based application that automatically answers frequently asked questions (FAQs).

It uses Natural Language Processing (NLP) techniques to understand user questions and find the most relevant answers from a stored collection of FAQs.

Instead of searching through information manually, users can simply type their questions and receive answers from the chatbot.

2. Objectives

- To develop an interactive FAQ chatbot.
- To use NLP techniques for processing user questions.
- To provide relevant answers automatically.
- To organize FAQs into multiple topics.
- To allow users to add new topics and FAQs easily.

3. Technologies Used

- Programming Language: Python
- Natural Language Processing: NLTK
- Machine Learning: Scikit-learn
- Text Vectorization: TF-IDF
- Similarity Measurement: Cosine Similarity
- Frontend: HTML, CSS and JavaScript
- Backend: Python HTTP Server
- Data Storage: JSON files

4. Key Features

- Interactive chatbot interface.
- NLP-based text processing.
- TF-IDF-based question matching.
- Cosine similarity for finding relevant answers.
- Confidence scoring for matching questions.
- Multiple FAQ topics.
- Ability to create new topics.
- Ability to add new questions and answers.
- JSON-based FAQ storage.
- Web-based and command-line interfaces.

5. Project Structure

FAQ-Chatbot/
│
├── faq_chatbot_advanced1.py
│
├── topics/
│   ├── general.json
│   └── other_topics.json
│
└── README.md

The "topics" folder stores FAQ information in JSON format. Topic files are created and managed by the application.

6. Installation

Step 1: Install Python

Download and install Python from:

https://www.python.org/downloads/

Step 2: Install Required Libraries

Open Command Prompt and execute:

python -m pip install scikit-learn nltk

Step 3: Open the Project Folder

Open Command Prompt inside the folder containing the Python file.

7. How to Run the Project

Run the Web Application

Execute:

python faq_chatbot_advanced1.py --web

After starting the server, open your browser and visit:

http://127.0.0.1:8000

Run the Desktop Application

python faq_chatbot_advanced1.py --gui

Run the Command-Line Application

python faq_chatbot_advanced1.py

8. How to Use the Chatbot

1. Open the chatbot application.
2. Select an available FAQ topic.
3. Type your question in the message box.
4. Click the Send button.
5. The chatbot searches its stored FAQs.
6. It displays the most relevant available answer.
7. Use the Add FAQ option to add new questions and answers.
8. Use the New Topic option to create another FAQ category.

9. How It Works

The chatbot follows these basic steps:

1. Input: Receives a question from the user.
2. Preprocessing: Cleans and processes the text.
3. Vectorization: Converts text into numerical representations using TF-IDF.
4. Similarity Matching: Uses cosine similarity to compare the user's question with stored questions.
5. Answer Retrieval: Finds the most relevant matching FAQ.
6. Output: Displays the corresponding answer.

10. Applications

- College and university enquiry systems.
- Customer support services.
- Product information systems.
- Online service assistance.
- Frequently asked question platforms.

11. Future Enhancements

- Integration with larger NLP models.
- Improved semantic understanding.
- Database integration.
- User authentication.
- Multilingual support.
- Deployment as a public website.

12. Conclusion

This project demonstrates how Natural Language Processing and machine learning techniques can be used to develop an automated FAQ answering system.

It provides an interactive platform where users can ask questions and receive relevant answers quickly.

The project also demonstrates practical applications of Python programming, NLP, text vectorization, and similarity measurement.

---

Project Type: Internship Project
Project Name: FAQ Chatbot Using NLP
Programming Language: Python
