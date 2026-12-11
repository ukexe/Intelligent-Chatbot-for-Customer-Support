FOR UBUNTU:

STEP 1: IMPORT REQUIRED MODULES

First, install the necessary modules by running the following commands in your terminal:

pip3 install transformers
pip3 install flask
pip3 install flask_ngrok
STEP 2: DOWNLOAD AND SAVE REQUIRED FILES

Download the dataset file "dialogs.txt" and store it in the home directory. Create a folder named "templates" and save the "index.html" template file in it. Store the "app.py" file in the home directory. STEP 3: TO RUN THE PROGRAM

METHOD 1: Using app.py

Run the following command in your terminal:

python3 app.py
The ngrok.py script will provide you with a URL where the application is running. Copy and paste this URL into your Chrome browser.

METHOD 2: Using Flask commands.

In your terminal, run the following commands:

export FLASK_APP=ngrok
export FLASK_ENV=development
flask run
The Flask application will provide you with a URL where it's running. Copy and paste this URL into your Chrome browser.

FOR WINDOWS :

METHOD 1. Using Command Prompt

Open Command Prompt and navigate to the folder containing the code files

Install dependencies:

pip install -r requirements.txt
Set FLASK_APP environment variable:
set FLASK_APP=app.py
Run the app:

flask run
Open http://localhost:5000 in your browser

METHOD 2. Using PowerShell

Open PowerShell and navigate to code folder Install dependencies:

 pip install -r .\requirements.txt
Set environment variable:

 $env:FLASK_APP = "app.py"
Run app:

 flask run
METHOD 3. Creating a Python Virtual Environment

Install virtualenv package globally Create a virtual environment in the project folder:

virtualenv venv
Activate the environment:

venv\Scripts\activate
Install dependencies:

pip install -r requirements.txt
Run app:

flask run
METHOD 4. Creating a batch file

Create a run.bat file in the code folder

Add the following:

@echo off
venv\Scripts\activate
set FLASK_APP=app.py
flask run
Double click the batch file to run the app

METHOD 5. Using an IDE like PyCharm

Open the project folder in PyCharm
Set up a virtual env in the IDE
Install dependencies
Run app.py from within the IDE