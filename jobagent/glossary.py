"""Plain-language descriptions of every skill in the dictionary. These are general knowledge written by the project team,
NOT facts from the postings. Shares and counts always come from the postings (computed by code)."""

GLOSSARY = {
    "Python": "A general-purpose programming language widely used for data work.",
    "SQL": "The standard language for asking questions of data stored in databases.",
    "Spark": "A tool for processing very large datasets across many computers.",
    "Scala": "A programming language often used together with Spark.",
    "Java": "A general-purpose programming language used in many large systems.",
    "AWS": "Amazon's cloud platform for storage, computing and data services.",
    "Azure": "Microsoft's cloud platform for storage, computing and data services.",
    "GCP": "Google's cloud platform for storage, computing and data services.",
    "Snowflake": "A cloud data warehouse for storing and analysing large amounts of data.",
    "Databricks": "A cloud platform for big-data processing and analytics, built around Spark.",
    "Airflow": "A tool for scheduling and monitoring automated data workflows.",
    "Kafka": "A tool for moving large streams of data between systems in real time.",
    "dbt": "A tool for transforming data inside a data warehouse using SQL.",
    "ETL/ELT": "Moving data from its sources into a warehouse and reshaping it for analysis.",
    "Data modeling": "Designing how data is organised into tables and relationships.",
    "Data warehousing": "Keeping cleaned data from many sources in one place for reporting.",
    "Data lake": "A large store that keeps raw data in its original form.",
    "Data pipelines": "Automated steps that move and prepare data from source to destination.",
    "Redshift": "Amazon's cloud data warehouse.",
    "BigQuery": "Google's cloud data warehouse.",
    "Hadoop": "An older framework for storing and processing big data across many computers.",
    "Hive": "A tool for running SQL-style queries on large datasets stored in Hadoop.",
    "NoSQL": "Databases that store data in flexible formats instead of fixed tables.",
    "MongoDB": "A popular NoSQL database that stores data as flexible documents.",
    "PostgreSQL": "A widely used open-source relational database.",
    "MySQL": "A widely used open-source relational database.",
    "Oracle": "A commercial database system used by many large organisations.",
    "Docker": "A tool for packaging software so it runs the same way everywhere.",
    "Kubernetes": "A system for running and managing many software containers.",
    "Terraform": "A tool for setting up cloud infrastructure from written configuration files.",
    "CI/CD": "Automatically testing and releasing code changes.",
    "Git": "A tool for tracking changes to code and working with others.",
    "Jenkins": "A tool for automating builds, tests and releases of software.",
    "Tableau": "A tool for building charts and dashboards from data.",
    "Power BI": "Microsoft's tool for building reports and dashboards.",
    "Looker": "Google's tool for business reports and dashboards.",
    "Azure Data Factory": "Microsoft's cloud service for building and scheduling data pipelines.",
    "Synapse": "Microsoft's cloud service for data warehousing and analytics.",
    "AWS Glue": "Amazon's cloud service for preparing and moving data.",
    "S3": "Amazon's cloud storage service.",
    "Machine learning": "Methods where computers learn patterns from data to make predictions.",
    "Pandas": "A Python library for working with tables of data.",
    "Linux": "A widely used operating system for servers.",
    "Shell scripting": "Writing small command-line scripts to automate tasks.",
    "REST APIs": "A common way for software systems to exchange data over the web.",
    "Flink": "A tool for processing continuous streams of data in real time.",
    "Cassandra": "A database designed to handle very large amounts of data across many servers.",
    "Elasticsearch": "A search engine for searching and analysing large volumes of text and logs.",
    "Data governance": "Rules and processes for managing data access, quality and compliance.",
    "Data quality": "Checking that data is accurate, complete and consistent.",
    "SSIS": "Microsoft's tool for building data-loading jobs for SQL Server.",
    "Informatica": "A commercial tool for integrating and moving company data.",
    "Talend": "A tool for building data integration pipelines.",
    "Agile": "A way of working in short cycles with frequent feedback.",
}


def band(pct: float) -> str:
    """How often postings mention a skill, in everyday words (a description of frequency, not a ranking of importance)."""
    if pct >= 40:
        return "Very common (40%+)"
    if pct >= 20:
        return "Common (20-39%)"
    return "Less common (under 20%)"
