## amb__attachment_1tab_val_technology_careers

```
companies: id (number) [1, 2, 3]; name (text) ['Company A', 'Company B', 'Company C']; location (text) ['New York', 'San Francisco', 'Boston']
roles: id (number) [1, 2, 3]; title (text) ['Software Engineer I', 'Software Engineer II', 'Software Engineer III']; technology_career (text) ['Software Developer', 'Data Analyst']; grade (text) ['Entry', 'Middle', 'Senior']
technologies: id (number) [1, 2, 3]; technology_name (text) ['GoLang', 'JavaScript', 'Python']
```

## amb__attachment_2tab_val_animal_study_careers

```
applications: id (number) [1, 2, 3]; applicantid (number) [1, 2, 3]; jobid (number) [1, 2, 3]; applicationdate (text) ['2022-01-05', '2022-01-06', '2022-01-07']; status (text) ['Pending', 'Rejected', 'Accepted']
companies: id (number) [1, 2, 3]; companyname (text) ['OceanTech Inc.', 'NatureDiscoverers', 'WildlifeGuardians']; location (text) ['New York', 'Los Angeles', 'San Francisco']; size (number) [500, 200, 300]
jobs: id (number) [1, 2, 3]; positiontitle (text) ['Marine Biologist', 'Zoologist', 'Software Engineer']; description (text) ['Research on coral reef ecosystems', 'Study of primate behavior', 'Design and develop software applications']; salary (number) [60000.0, 55000.0, 70000.0]; posteddate (text) ['2022-01-01', '2022-01-02']
marine_biologists: id (number) [1, 2, 3]; name (text) ['Alice', 'Bob', 'Charlie']; age (number) [30, 28, 35]; specialization (text) ['Coral Reefs', 'Whales', 'Fish Behaviour']; experience (text) ['5 years', '2 years', '7 years']
skills: id (number) [1, 2, 3]; skillname (text) ['Scuba Diving', 'Field Research', 'Data Analysis']; level (text) ['Advanced', 'Expert', 'Beginner']; proficiencyscore (number) [85, 90, 45]
zoologists: id (number) [1, 2, 3]; name (text) ['Eve', 'Frank', 'Grace']; age (number) [32, 26, 31]; specialization (text) ['Primates', 'Herpetology', 'Entomology']; experience (text) ['5 years', '3 years', '8 years']
```

## amb__scope_health_reporters_topics

```
articles: articleid (number) [1, 2, 3]; title (text) ['Understanding Diabetes', 'The Importance of a Balanced Diet', 'Depression and Its Impact on Society']; content (text) ['A comprehensive article on diabetes...', 'An insightful piece about the significance of balanced diets...', 'A thought-provoking exploration of depression...']; publishdate (text) ['2024-01-30 19:01:54']; reporterid (number) [1, 5, 3]
health_reporters: reporterid (number) [1, 2, 3]; name (text) ['Alice Johnson', 'Bob Smith', 'Carol Brown']; email (text) ['alice@journalist.com', 'bob@journalist.com', 'carol@journalist.com']
health_reporters_topics: reporterid (number) [1, 2, 3]; topicid (number) [4, 1]; primarykey (number) [1, 2, 3]
sources: sourceid (number) [1, 2, 3]; name (text) ['WebMD', 'Mayo Clinic', 'Johns Hopkins Medicine']; url (text) ['https://www.webmd.com/', 'https://www.mayoclinic.org/', 'https://www.hopkinsmedicine.org/']
topics: topicid (number) [1, 2, 3]; name (text) ['Nutrition', 'Mental Health', 'Diseases']
```

## amb__scope_loan_applications_requirements

```
applicant_details: applicantid (number) [1, 2, 3]; fullname (text) ['Jack Black', 'Jill Green', 'Steve Blue']; age (number) [30, 28, 35]; occupation (text) ['Engineer', 'Doctor', 'Teacher']
employee_details: employeeid (number) [1, 2, 3]; fullname (text) ['John Doe', 'Jane Smith', 'Tom Brown']; position (text) ['Manager', 'Officer', 'Assistant Manager']
loan_applications: applicationid (number) [1, 2, 3]; customername (text) ['Jack Black', 'Jill Green', 'Steve Blue']; amountmoney (number) [10000.0, 15000.0, 20000.0]
loan_applications_requirements: appid (number) [1, 2, 3]; reqid (number) [1, 3]
requirements: requirementid (number) [1, 2, 3]; requirementdescription (text) ['Employment Verification', 'Income Statement', 'Credit History Report']
```

## amb__vague_2cols_budget

```
actors: id (number) [1, 2, 3]; firstname (text) ['Leonardo', 'Tom', 'Joseph']; lastname (text) ['DiCaprio', 'Hardy', 'Gordon-Levitt']; birthdate (text) ['1974-11-11', '1977-09-15', '1981-02-17']; roleinfilms (text) ['Lead Actor', 'Supporting Actor', 'Lead Actress']
awards: id (number) [1, 2, 3]; awardtitle (text) ['Best Director', 'Best Supporting Actor', 'Best Original Screenplay']; filmid (number) [1]; yearofaward (number) [2011]
directors: id (number) [1, 2, 3]; name (text) ['Christopher Nolan', 'Quentin Tarantino', 'Martin Scorsese']; birthdate (text) ['1970-07-30', '1963-03-27', '1942-11-22']; nationality (text) ['British', 'American', 'Mexican']
films: id (number) [1, 2, 3]; title (text) ['Inception', 'Pulp Fiction', 'Taxi Driver']; releaseyear (number) [2010, 1994, 1976]; production_cost (number) [160000000.0, 8000000.0, 2000000.0]; marketing_expense (number) [150000000.0, 1000000.0, 5000000.0]; genre (text) ['Action/Science Fiction', 'Crime/Drama', 'Thriller/Drama']; directorid (number) [1, 2, 4]; producerid (number) [1, 3, 5]
producers: id (number) [1, 2, 3]; name (text) ['David Heyman', 'Jeremy Kleiner', 'Dede Gardner']; company (text) ['Heyday Films', 'Anonymous Content', 'Plan B Entertainment']; networth (number) []
roles: id (number) [1, 2, 3]; actorid (number) [1, 2, 3]; charactername (text) ['Dom Cobb', 'Eames', 'Edward Alderson']; salary (number) [10000000.0, 5000000.0, 4000000.0]; filmid (number) [1]
```

## amb__vague_2cols_release_date

```
actors: id (number) [1, 2, 3]; first_name (text) ['John', 'Uma', 'Leonardo']; last_name (text) ['Travolta', 'Thurman', 'DiCaprio']; date_of_birth (text) ['1954-02-18', '1970-04-29', '1974-11-11']; gender (text) ['Male', 'Female']
directors: id (number) [1, 2, 3]; name (text) ['Quentin Tarantino', 'Christopher Nolan', 'Martin Scorsese']; birth_date (text) ['1963-03-27', '1970-07-30', '1942-11-22']; nationality (text) ['American', 'British', 'Mexican']
filmcrew: id (number) []; member_type (text) []; full_name (text) []; birth_date (text) []
moviecast: movie_id (number) [1, 2, 3]; actor_id (number) [1, 2, 3]; role (text) ['Hitman', 'Mia Wallace', 'Dom Cobb']
moviecrew: movie_id (number) []; crew_member_id (number) []; position_held (text) []
movies: id (number) [1, 2, 3]; title (text) ['Pulp Fiction', 'Inception', 'The Departed']; release_year (number) [1994, 2010, 2006]; genre (text) ['Crime/Drama', 'Science Fiction', 'Crime/Thriller']; streaming_release_date (text) ['1994-10-14', '2010-07-16', '2006-10-05']; theatrical_release_date (text) ['1994-10-10', '2010-07-16', '2006-08-04']; director_id (number) [1, 2, 3]
```

