# DataLens
### Make Data Make Sense.

DataLens is a web-based CSV data analysis application built with Python and Flask. It allows users to upload datasets, explore their contents, view visualisations and ask questions about their data without needing to write code.

The application uses Python and Pandas to analyse uploaded data and JavaScript with Chart.js to display interactive visualisations. Its Ask DataLens feature uses a rule-based approach to interpret questions and calculate answers directly from the dataset.

## Overview

Working with datasets can involve writing formulas, creating pivot tables or using programming languages to understand what the data contains. DataLens aims to make this process more accessible by bringing common data exploration and analysis features together in one interface.

It is designed for students, small businesses, researchers and anyone who wants to explore data more easily.

With DataLens, users can:
- Explore the structure and contents of a CSV dataset.
- Identify missing values and duplicate records.
- View summary statistics and automatic observations.
- Compare values across different categories.
- Explore patterns and trends through charts.
- Ask questions about their dataset in plain English.

## Privacy and Security

DataLens currently runs locally and processes uploaded CSV files on the application server.

- Uploaded datasets are stored temporarily in the local `uploads/` directory.
- Each uploaded dataset is assigned a randomly generated filename.
- File uploads are limited to 10 MB.
- Uploaded files can be removed using the reset function.
- The application includes a three-hour file cleanup mechanism.
- Dataset contents are processed locally by the application and are not sent to an external generative AI service.

Please avoid uploading confidential, personal or sensitive information.

DataLens is currently a portfolio project and has not been configured as a production service for public use.

## Features

| Feature | Description |
|---|---|
| CSV upload | Upload a CSV file through the application to begin analysing a dataset. |
| Dataset overview | View key information about the dataset, including its dimensions and column information. |
| Automatic insights | Generate observations from the uploaded data, highlighting useful statistics and patterns. |
| Data quality | Identify missing values and duplicate records. |
| Interactive data table | Search, sort and navigate through dataset records. |
| Data visualisations | Display data through interactive charts using Chart.js. |
| Group comparisons | Aggregate numerical values across categories using calculations such as totals, averages, medians and counts. |
| Ask DataLens | Ask questions in plain English and receive calculated answers, explanations and supporting results. |
| Detailed statistics | Explore numerical statistics and categorical value frequencies. |

## Screenshots

Add screenshots of the application here to demonstrate its main features.

| Dataset overview | Charts and comparisons |
|---|---|
| Add overview screenshot | Add charts screenshot |

| Ask DataLens | Interactive data table |
|---|---|
| Add assistant screenshot | Add table screenshot |

## Technology stack

| Area | Technologies |
|---|---|
| Backend | Python, Flask |
| Data analysis | Pandas, NumPy |
| Frontend | HTML5, CSS3, JavaScript |
| Templates | Jinja2 |
| Visualisations | Chart.js |
| File handling | Werkzeug |
| Testing | pytest |

The application uses a lightweight technology stack without requiring a frontend framework or a database. It does not require an external AI API to perform its current data analysis.

## Project structure

```text
DataLens/
│
├── backend/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── storage.py
│   ├── analysis.py
│   ├── charts.py
│   ├── table.py
│   ├── assistant.py
│   └── formatting.py
│
├── frontend/
│   ├── assets/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── index.html
│
├── tests/
├── uploads/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How it works

DataLens is organised into a backend and a frontend, with each part responsible for a different aspect of the application.

1. **Frontend:** The HTML provides the page structure, CSS controls the appearance and JavaScript handles browser interactions.
2. **Flask application:** `app.py` manages the application and connects the frontend to the backend functionality.
3. **Data loading:** The data-loading module reads uploaded CSV files and prepares them for analysis.
4. **Data analysis:** Pandas and NumPy perform calculations, generate statistics and identify patterns in the dataset.
5. **Visualisations:** Chart data is prepared by the backend and displayed in the browser using Chart.js.
6. **Ask DataLens:** The assistant interprets questions, identifies relevant columns and filters, selects an appropriate calculation and returns a structured answer.

## Ask DataLens

Ask DataLens allows users to interact with their dataset using natural-language questions.

It is currently a rule-based assistant rather than a generative AI model. Instead of generating answers from an external language model, it uses a collection of rules to interpret questions and calculate results from the uploaded data.

The process involves four stages:

1. **Question recognition:** The assistant normalises the question and identifies column names, common synonyms and category values.
2. **Intent detection:** It identifies the type of calculation requested using keywords such as `average`, `total`, `highest`, `correlated` and `over time`.
3. **Data analysis:** It uses Pandas to calculate the requested result.
4. **Answer generation:** It returns an answer with an explanation and, where appropriate, a supporting table or chart.

The assistant supports questions involving:

- Dataset size and available columns.
- Missing values and duplicate records.
- Averages, medians, totals and other numerical statistics.
- Highest and lowest values.
- Most and least common categories.
- Comparisons between groups.
- Category-based filtering.
- Correlations between numerical variables.
- Trends across time periods.

For example, using a sales dataset, users can ask:

| Type | Example questions |
|---|---|
| General | How many rows are there? |
| General | What columns are available? |
| Data quality | How many missing values are there? |
| Statistics | What is the average Revenue? |
| Statistics | What is the standard deviation of Profit? |
| Categories | What is the most common Region? |
| Comparisons | Which region has the highest revenue? |
| Comparisons | What is the total revenue for each category? |
| Filtering | What is the total revenue in the North? |
| Relationships | Is Revenue correlated with Profit? |
| Trends | Is Revenue increasing over time? |

The assistant also provides suggested questions based on the columns available in the uploaded dataset.

## Installation

### Requirements

- Python 3.10 or newer.
- Git.
- pip.

### 1. Clone the repository

```bash
git clone https://github.com/enesa2009/DataLens.git
cd DataLens
```

### 2. Create a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the application

Start the Flask application:

```bash
python app.py
```

Open the following address in your browser:

```text
http://127.0.0.1:5550
```

Once the application is running, you can upload a CSV dataset and begin exploring its contents.

## Running tests

If the test dependencies are installed, run:

```bash
python -m pytest
```

## Security and privacy

DataLens is designed to handle uploaded datasets carefully.

The application uses server-side file handling and validation rather than relying solely on browser checks. Uploaded data is processed by the application for analysis.

Datasets can contain sensitive information, so users should avoid uploading confidential or personally identifiable information unless they understand how and where the application stores and processes files.

The application does not currently send uploaded datasets to an external generative AI service.

## Future improvements

Potential future developments include:

- Excel spreadsheet upload support.
- Downloadable analysis reports.
- Exporting charts and visualisations.
- Correlation heatmaps.
- More advanced statistical analysis.
- Data cleaning tools.
- Interactive filtering across the dashboard.
- Comparing multiple datasets.
- Optional AI-powered question answering, with explicit user consent before any dataset is shared externally.

## Author

Created by **Enesa** as a portfolio project demonstrating full-stack web development, data analysis, Python programming and user interface design.

**GitHub:** https://github.com/enesa2009

## Licence

This project is licensed under the MIT Licence.