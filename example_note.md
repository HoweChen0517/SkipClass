# 25S2-SD6104-week2_lect_tues

## **✏️ Lesson ​Recap**

1. ### Why Data Preparation Matters

Real-world data is typically ​**raw and messy**​, coming from sources such as:

* Logs
* Sensor data
* Government datasets
* Climate and geospatial data

Common problems:

* No standard format or schema
* Missing columns or values
* Invalid characters / mixed encodings
* Irrelevant rows
* Values that violate expected patterns

👉 **Raw data​ is rarely ready for analysis or modeling.**

A major misconception:

> Data science is mainly about running algorithms.

Reality:

> **80% or more of a data scientist’s time is spent on data preparation.**Modeling is only the final step.

2. ### What Is Data Preparation?

Data Preparation (also called ​**data wrangling**​) refers to early-stage preprocessing where data is:

* Identified
* Extracted
* Transformed
* Cleaned
* Integrated

It involves transformation at three levels:

* **Structural**
* **Syntactic**
* **Semantic**

3. ### Data Science as a Workflow

Data preparation is part of a larger pipeline:

```Plain
Data Preparation
→ Data Management
→ Modeling & Analytics
→ Explanation & Dissemination
→ Applications & Decisions
```

All stages are influenced by:

* Security & privacy
* Ethics & policy
* Psychology & economics

4. ### Core Data Preparation Tasks (Very Important)

There are ​**six main tasks**​:

1. #### Data Discovery

* Collect data from multiple sources
* Identify patterns and missing values

2. #### Data Validation / Profiling

* Apply rules and constraints
* Check correctness, completeness, and quality

3. #### Data Structuring

* Create or update schema
* Change encodings
* Transform formats

4. #### Data Enrichment

* Add external or supplementary information
* Increase data value

5. #### Data Filtering

* Generate subsets
* Remove irrelevant rows
* Extract text parts

6. #### Data Cleaning

* Remove or replace inaccurate values
* Deduplication
* Fill missing values
* Remove whitespace and noise

5. ### Real Examples from the Lecture
6. #### Example 1: Government Survey Data

Raw Excel files contained:

* Multiple tables mixed together
* Preamble and comment rows
* Missing headers
* Inconsistent null values
* Misaligned rows/columns

To make it machine-readable:

* Split tables
* Remove preamble
* Unify null representations
* Drop empty rows
* Fill missing values
* Transpose tables
* Add headers

2. #### Example 2: Conference Peer Review & COI Detection

Goal: automatically detect ​**undeclared conflicts of interest (COI)**​.

Raw submission data had:

* Authors and reviewers mixed in columns
* Non-English names
* Inconsistent affiliations
* Messy email formats
* Missing collaboration history

Required preparation:

* Extract author/reviewer names and affiliations
* Normalize institution names
* Split emails
* Add collaboration and affiliation history

Without proper data preparation, automated fairness checking is impossible.

6. ### Key Conclusions

* Data preparation is **not a single step**
* It is a **multi-stage, iterative process**
* It dominates real-world data science effort (≈80%)

7. ### Course Goals

By the end of SD6104, you should be able to:

* Understand the importance of data preparation
* Explain data workflows
* Perform major data preparation tasks
* Apply computational techniques for cleaning and transformation
* Design (semi-)automated solutions for real-world data problems

Topics include:

* Data profiling
* Data transformation (structuring, enrichment, refinement)
* Bias in data preparation
* Data cleaning

---

## **💡 Key Takeaways By Teacher**

* Topic: data workflow and data preparation fundamentals (conceptual, computational work starts later).
* Value of data: indirect value (human decision-making) vs direct value (automated systems). Indirect value is a prerequisite for direct value.
* Data abstraction: records (rows) and fields/attributes (columns). Data can be more complex but this model guides manipulation.
* Three stages of data workflow: raw -> refined -> production; most projects end in refined stage.
* Raw stage focuses on data discovery and metadata creation; refined stage involves transformation, cleaning, and quality assessment; production prepares data for automated services.
* Ingestion and storage: schema-on-write (relational DB) vs schema-on-read (file system). Choice depends on application.
* Data understanding dimensions and guiding questions:
  * Structure: access by position vs name; heterogeneity of records.
  * Granularity: whether fields contain atomic values or multiple entities.
  * Accuracy/consistency: misspellings, truncation, outliers, inconsistent formats.
  * Temporality: timestamps, freshness, conflicting values over time.
  * Scope: attribute coverage, missing records, duplicates, bias from removed records.
* Motivation for data prep: time/cost, scale, organizational capacity mismatch, and enabling faster analytics.

---

## **‼️ Important Notification**

* Next lecture will cover refined/production stages and an example class; a real dataset file will be provided in the example class folder (no date specified).

---

## **📅 TODO**

* Review slides on raw stage questions (structure, granularity, accuracy, temporality, scope).

When the example dataset is released, inspect it and prepare observations for class discussion.

Map these stages to your capstone/project workflow (likely ends at refined stage).

---

## **🙋 Attendance Check**

* Not mentioned in recording.
