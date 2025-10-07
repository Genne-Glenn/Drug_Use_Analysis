import pandas as pd
import numpy as np
import sklearn
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from scipy.spatial.distance import pdist
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans, AgglomerativeClustering,  BisectingKMeans
from sklearn.metrics import silhouette_score,calinski_harabasz_score,davies_bouldin_score
from mlxtend.frequent_patterns import apriori
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import BayesianRidge
from mlxtend.frequent_patterns import apriori,association_rules
from mlxtend.preprocessing import TransactionEncoder
from collections import Counter
import re


#Global Variables will be created here and then the streamlit function used later for interaction
Raw_df=pd.read_excel("/Users/genneglenn/PycharmProjects/PythonProject/LONG_ESSAY/nhis_claims_final data.xlsx")

Raw_df_head=Raw_df.head(20)

#DATA CLEANING

#remove actual surnames and first names and replace them with abbreviations
Raw_df["Surname"]=Raw_df["Surname"].str[0]
Raw_df["Other Names"]=Raw_df["Other Names"].str[0]
Raw_df["Physician/Clinician"]=Raw_df["Physician/Clinician"].str[:3]


#FEATURE ENGINEERING
#Add Surnames and Other Names into one new column
Raw_df["Full Name"]=Raw_df["Other Names"]+ Raw_df["Surname"]

#Creating Age column from Date of birth
Raw_df["Date of Birth"]=pd.to_datetime(Raw_df["Date of Birth"],
                                       format="%d-%b-%Y")
reference_date=pd.Timestamp("2023-11-30")
Raw_df["Age"]=(reference_date-Raw_df["Date of Birth"]).dt.days//365.25
Raw_df["Age"]=Raw_df["Age"].astype(int)

#Rename Total NHIS column for better understanding
Raw_df=Raw_df.rename(columns={"Total NHIS":"Total Spent"})

#Dropping columns that won't be used for analysis and creating our new dataset
#Dataset to be used is hd
hd=Raw_df.drop(["Surname","Other Names",
                "Total Cost Medicines","Tariff Amount",
                "Outcome", "Medicine 1","Medicine 2",
                "Medicine 3","Medicine 4","Date of Birth"],
               axis=1)

#creating sidebar options and using conditional statements(if,elifs)
display = st.sidebar.selectbox("Choose which step you want to view in the selectbox below:",
                               (
                                "RAW DATA OVERVIEW AND CLEANING",
                                "PROJECT DATA OVERVIEW AND EDA",
                                "DATA PREPROCESSING",
                                "KNOWLEDGE DISCOVERY IN DATA",
                                "CLUSTERING",
                                "MARKET BASKET ANALYSIS",)
                               )

if display == "RAW DATA OVERVIEW AND CLEANING":
    st.subheader("RAW DATA FROM HOSPITAL OVERVIEW(FIRST 20 ROWS)")
    st.write(Raw_df_head)

    st.subheader("CLEANING OF RAW DATA")
    st.write("THE FOLLOWING WERE DONE")
    st.write("i) CREATING AGE FROM DATE OF BIRTH,ADDING NAMES TOGETHER")
    st.write("ii)ANONYMIZING NAMES HOSPITALS AND PATIENTS")
    st.write("iii) DELETING SOME COLUMNS NOT NEEDED FOR THE PROJECT")
    st.write(hd)

elif display == "PROJECT DATA OVERVIEW AND EDA":
    st.subheader("DATA TO BE USED FOR PROJECT")
    st.write(hd)

    st.subheader("EXPLORATORY DATA ANALYSIS")
    hd_shape=hd.shape
    hd_datatypes=hd.dtypes
    st.write("INFO ABOUT SHAPE", hd_shape)
    st.write("INFO ABOUT DATA TYPE", hd_datatypes)

    missing_count=hd.isnull().sum()
    hd_null_percentage=(hd.isnull().sum()/len(hd)*100).round(2)
    hd_missing_summary=pd.DataFrame({
     "MissingCount": missing_count,
     "MissingPercent":hd_null_percentage
     })
    st.write("NULL VALUES",hd_missing_summary)

    duplicate_rows=hd.duplicated(subset=["Hospital Record No."])
    hd_duplicates=duplicate_rows.sum()
    st.write("DUPLICATES",hd_duplicates)

    Diagnosis_value_counts_hd = hd["Diagnosis"].value_counts()
    Medicines_value_counts_hd = hd["Medicines"].value_counts()
    st.write("UNIQUE DIAGNOSIS",Diagnosis_value_counts_hd)
    st.write("UNIQUE PRESCRIPTIONS",Medicines_value_counts_hd)

    describe_hd = hd.describe()
    st.write("DESCRIPTIVE STATISTICS",describe_hd)

    st.subheader("HISTOGRAM PLOTS")
    numerical_features =hd.select_dtypes(include=np.number).columns.tolist()
    ncols = 3
    nrows = (len(numerical_features) + ncols - 1) // ncols

    # Create the figure and subplots with the specified layout
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 5 * nrows))
    axes = axes.flatten()

    for i, col in enumerate(numerical_features):
        sns.histplot(data=hd, x=col, kde=True, ax=axes[i], color='skyblue')
        axes[i].set_title(col)
        axes[i].set_ylabel('Frequency')
        axes[i].set_xlabel('')

    # Hide any empty subplots if the total number doesn't perfectly fill the grid
    for j in range(len(numerical_features), len(axes)):
        fig.delaxes(axes[j])
    st.pyplot(fig)

    st.subheader("BOX PLOTS OF VARIABLES SHOWING OUTLIERS")
    ncols1 = 3
    nrows1 = (len(numerical_features) + ncols1 - 1) // ncols1
    fig, axes = plt.subplots(nrows=nrows1, ncols=ncols1, figsize=(15, 5 * nrows))
    axes = axes.flatten()

    for i, col in enumerate(numerical_features):
        sns.boxplot(y=hd[col], color='skyblue', ax=axes[i])
        axes[i].set_title(col)
        axes[i].set_ylabel('Frequency')
        axes[i].set_xlabel('')

    for j in range(len(numerical_features), len(axes)):
        fig.delaxes(axes[j])
    st.pyplot(fig)


elif display == "DATA PREPROCESSING":
    st.write(" FOR DATA CLEANING , MAIN THINGS TO WORK ON ARE:")
    st.write("(i) DUPLICATES IN THE DATA")
    st.write("(ii) MISSING VALUES TO BE IMPUTED")

    duplicate_rows = hd.duplicated(subset=["Hospital Record No."])
    hd_duplicates = duplicate_rows.sum()
    st.write("Duplicates found were ", hd_duplicates, "rows")

    st.write("DROPPING DUPLICATES")
    hd_cleaned = hd.drop_duplicates(subset=['Hospital Record No.'], keep='first')
    st.write("Previous data size was", hd.shape)
    st.write("Current size after dropping duplicates is", hd_cleaned.shape)

    st.subheader("IMPUTATION OF MISSING VALUES")
    st.write("MAIN COLUMNS FOR IMPUTATION ARE THE MEDICINES AND TOTAL SPENT COLUMN")
    st.write(" FOR THE MEDICINES COLUMN THREE METHODS WERE USED AND THEIR RESULTS ANALYZED")


    TARGET_COLs = 'Medicines'
    GROUP_COLs = 'Diagnosis'
    FEATURE_COLSs = ['Diagnosis', 'Age']
    df_original = hd_cleaned.copy()

    # Separate the dataset into the two main groups based on the target column's missingness
    df_train = df_original[df_original[TARGET_COLs].notna()].copy()
    df_missing = df_original[df_original[TARGET_COLs].isna()].copy()
    impute_indices = df_missing.index

    # Preprocessing for Model-Based Imputation (RF and k-NN)
    # Impute NaNs in feature columns for a clean X matrix
    for col in FEATURE_COLSs:
        if df_train[col].dtype == 'object' or df_train[col].dtype == 'category':
            mode_val = df_train[col].mode().iloc[0]
            df_train[col].fillna(mode_val, inplace=True)
            df_missing[col].fillna(mode_val, inplace=True)
        elif df_train[col].dtype in ['int64', 'float64']:
            median_val = df_train[col].median()
            df_train[col].fillna(median_val, inplace=True)
            df_missing[col].fillna(median_val, inplace=True)

    # Encode the target for classification models
    le = LabelEncoder()
    df_train['Target_Encoded'] = le.fit_transform(df_train[TARGET_COLs])

    # One-Hot Encode the feature matrices (X)
    X_train = pd.get_dummies(df_train[FEATURE_COLSs], drop_first=True)
    y_train = df_train['Target_Encoded']
    X_missing = pd.get_dummies(df_missing[FEATURE_COLSs], drop_first=True)

    # Align columns for prediction
    X_missing = X_missing.reindex(columns=X_train.columns, fill_value=0)

    #Random Forest Imputation
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_predictions_encoded = rf_model.predict(X_missing)
    rf_imputed = le.inverse_transform(rf_predictions_encoded)


    # Probabilistic Group Imputation (PGI)
    def probabilistic_impute(row, prob_matrix, fallback):
        """Randomly selects a medicine based on the probabilities for the row's Diagnosis."""
        diagnosis = row[GROUP_COLs]
        if diagnosis in prob_matrix.index:
            probs = prob_matrix.loc[diagnosis]
            return np.random.choice(probs.index, p=probs.values)
        else:
            return fallback


    # Calculate PGI matrix from training data
    prob_matrix = (
        df_train.groupby(GROUP_COLs)[TARGET_COLs]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
    )
    overall_mode = df_train[TARGET_COLs].mode().iloc[0]

    pgi_imputed = df_missing.apply(
        lambda row: probabilistic_impute(row, prob_matrix, overall_mode),
        axis=1
    ).values

    # k-Nearest Neighbors Imputation
    # Using k-NN as a classifier (k=5)
    knn_model = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    knn_model.fit(X_train, y_train)
    knn_predictions_encoded = knn_model.predict(X_missing)
    knn_imputed = le.inverse_transform(knn_predictions_encoded)

    #Prepare Comparison Table
    comparison_df = df_original.loc[impute_indices, [GROUP_COLs, 'Age']].copy()
    comparison_df.rename(columns={GROUP_COLs: 'Diagnosis'}, inplace=True)

    comparison_df['RF Imputed Medicine'] = rf_imputed
    comparison_df['PGI Imputed Medicine'] = pgi_imputed
    comparison_df['k-NN Imputed Medicine'] = knn_imputed

    # Create a summary table showing the top 5 imputed values for each method
    summary_table = pd.DataFrame({
        'RF Imputed': comparison_df['RF Imputed Medicine'].value_counts(),
        'PGI Imputed': comparison_df['PGI Imputed Medicine'].value_counts(),
        'k-NN Imputed': comparison_df['k-NN Imputed Medicine'].value_counts()
    }).fillna(0).sort_index()

    st.write(comparison_df)

    st.write("From the three comparisons, the PGI gave the best imputation results hence we will keep that")

    # Create the FINAL imputed dataset using the PGI results
    final_imputed_df = df_original.copy()

    # Use the indices of the missing rows to update the TARGET_COLs column
    # The target column name is stored in TARGET_COLs (which is 'Medicines')
    final_imputed_df.loc[impute_indices, TARGET_COLs] = pgi_imputed

    st.write("VERIFYING THE AMOUNT OF MISSING VALUES IN THE MEDICINES COLUMN AFTER IMPUTATION")
    missing_check = final_imputed_df.isna().sum()
    st.write(missing_check)

    st.subheader("IMPUTATION FOR TOTAL SPENT COLUMN")
    st.write("FOR TOTAL SPENT COLUMN, MICE WILL BE USED FOR IMPUTATION")

    dfb = final_imputed_df.copy()


    TARGET_COLb = 'Total Spent'
    NUMERICAL_COLSb = ['Age']  # Other numerical columns relevant to spending
    CATEGORICAL_COLSb = ['Diagnosis', 'Gender']  # Other categorical columns relevant to spending
    ALL_FEATURE_COLSb = [TARGET_COLb] + NUMERICAL_COLSb + CATEGORICAL_COLSb
    # The IterativeImputer will operate on all columns in ALL_FEATURE_COLS

    # Define Preprocessor for Mixed Data Types
    # We use ColumnTransformer to apply OHE to categorical columns and leave numerical columns as is.
    preprocessor = ColumnTransformer(
        transformers=[
            # OHE for categorical features (handles new categories during imputation by ignoring them)
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLSb),
            # Pass through numerical features
            ('num', 'passthrough', [TARGET_COLb] + NUMERICAL_COLSb)
        ],
        remainder='drop'  # Drop any columns not specified
    )

    # Fit and Transform the data to the numerical matrix
    # We only apply this to the relevant feature columns
    data_processed = preprocessor.fit_transform(dfb[ALL_FEATURE_COLSb])
    data_processed_df = pd.DataFrame(data_processed)

    # Identify the index of the 'Total Spent' column in the new matrix
    # This is usually the first numerical column (after all the OHE columns)
    # The column order is: [OHE Categories] then [Total Spent, Age, ...]
    total_spent_idx = len(preprocessor.named_transformers_['cat'].get_feature_names_out(CATEGORICAL_COLSb))

    # Initialize and Run the Iterative Imputer (MICE)
    imputer = IterativeImputer(
        estimator=BayesianRidge(),  # Robust linear estimator
        max_iter=10,
        random_state=42,
        initial_strategy='median'
    )

    # Apply imputation to the numerical matrix
    imputed_datab = imputer.fit_transform(data_processed_df)

    #  Extract the imputed 'Total Spent' column
    # Since 'Total Spent' was included in the 'passthrough', it's one of the last columns
    # in the imputed matrix, specifically at the index calculated above.
    imputed_spent_values = imputed_datab[:, total_spent_idx].round(0)

    # Update the original DataFrame
    dfb[TARGET_COLb] = imputed_spent_values

    # Assign the final result back to your working DataFrame
    hd_cleaned_imputed_spent = dfb.copy()

    #displaying imputed values
    imputed_indices = final_imputed_df[TARGET_COLb].isna()

    imputed_rows = hd_cleaned_imputed_spent[imputed_indices].copy()

    # Create a comparison table
    imputation_summary = imputed_rows[['Diagnosis', 'Age', TARGET_COLb]].rename(
        columns={TARGET_COLb: 'Imputed Total Spent'}
    )


    st.write("ROWS THAT WERE IMPUTED ALONG WITH VALUES INCLUDE")
    st.write(imputation_summary)

    # Display the verification of the final column
    missing_check = hd_cleaned_imputed_spent[TARGET_COLb].isna().sum()
    st.write("Now the total missing values are:" ,missing_check)

    st.subheader("FINAL CLEANED DATASET")

    #the final dataset should be made a global variable so its accessible everywhere

    final_df= hd_cleaned_imputed_spent.copy()


    st.write("the last row has to be dropped since ot has wellkid as a diagnosis from the unique values checked earlier")
    st.write("Wellkid is a drug and not a diagnosis hence will be dropped now and the final dataset kept for further work")


    final_df = final_df.iloc[:-1]  # slicing used for simplicity

    # ENHANCED MEDICINE CLEANING CODE
    st.subheader("CLEANING MEDICAL ABBREVIATIONS AND TIMING WORDS FROM MEDICINES COLUMN")


    def clean_medicines_enhanced(text):
        if pd.isna(text):
            return text

        text = str(text)

        # List of medical abbreviations and timing words to remove
        words_to_remove = [
            # Timing abbreviations
            'apply', 'applied', 'applying',
            'tds', 't.d.s', 't ds', 't.d.s.', 'td',
            'bd', 'b.d', 'b.d.', 'b d',
            'od', 'o.d', 'o.d.', 'o d',
            'qds', 'q.d.s', 'q.d.s.', 'q ds',
            'nocte', 'nocte.', 'noct',
            'mane', 'mane.', 'man',
            'noone', 'noon',
            'night', 'nights',
            'morning', 'mornings',
            'evening', 'evenings',
            'bedtime', 'bed time',
            'daily', 'day',
            'days', 'day\'s',

            # General medical terms
            'none', 'na', 'n/a',
            'after', 'before', 'with', 'without',
            'meals', 'food', 'meal',
            'tablet', 'tablets', 'tab', 'tabs',
            'capsule', 'capsules', 'cap', 'caps',
            'syrup', 'syrups',
            'injection', 'injections', 'inj',
            'cream', 'creams',
            'ointment', 'ointments',
            'drops', 'drop',
            'spray', 'sprays',
            'powder', 'powders',

            # Directions
            'oral', 'orally',
            'topical', 'topically',
            'apply', 'application',
            'use', 'using',
            'take', 'taking'
        ]

        # Create regex pattern to match these words as whole words
        pattern = r'\b(?:' + '|'.join(re.escape(word) for word in words_to_remove) + r')\b'

        # Remove these words (case insensitive)
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)

        # Remove numbers that stand alone (like "5" for days) but keep dosage numbers
        text = re.sub(r'\b\d+\b(?!\s*(?:mg|ml|mcg|g|iu|%|x|\d))', '', text)

        # Clean up extra spaces and punctuation
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single space
        text = re.sub(r'^[,\s]+|[,\s]+$', '', text)  # Trim leading/trailing commas and spaces
        text = re.sub(r'\s*,\s*', ', ', text)  # Standardize comma spacing
        text = re.sub(r'\s*;\s*', '; ', text)  # Standardize semicolon spacing
        text = re.sub(r'\s*/\s*', '/', text)  # Keep slashes together (for combos)

        # Remove any remaining isolated punctuation
        text = re.sub(r'^\s*[,\-;]\s*', '', text)

        return text.strip() if text.strip() else np.nan


    # Apply the enhanced cleaning function
    initial_count = final_df['Medicines'].notna().sum()
    final_df['Medicines'] = final_df['Medicines'].apply(clean_medicines_enhanced)

    # Remove rows where Medicines became empty after cleaning
    final_df = final_df[final_df['Medicines'].notna()]
    final_df = final_df[final_df['Medicines'] != '']

    final_count = final_df['Medicines'].notna().sum()

    # Show before and after examples
    st.write("**Before and After Cleaning Examples:**")

    # Get some samples that likely had these words
    sample_indices = []
    for idx in final_df.index[:20]:
        original_text = hd_cleaned_imputed_spent.loc[
            idx, 'Medicines'] if idx in hd_cleaned_imputed_spent.index else "N/A"
        cleaned_text = final_df.loc[idx, 'Medicines'] if idx in final_df.index else "N/A"
        if original_text != cleaned_text and pd.notna(cleaned_text):
            sample_indices.append(idx)
        if len(sample_indices) >= 5:
            break

    comparison_data = []
    for idx in sample_indices:
        original = hd_cleaned_imputed_spent.loc[idx, 'Medicines'] if idx in hd_cleaned_imputed_spent.index else "N/A"
        cleaned = final_df.loc[idx, 'Medicines'] if idx in final_df.index else "N/A"
        comparison_data.append({'Before': original, 'After': cleaned})

    if comparison_data:
        comparison_df = pd.DataFrame(comparison_data)
        st.write(comparison_df)
    else:
        st.write("No significant changes detected in the first 20 rows.")

    # Show unique medicines after cleaning
    st.write("**Sample of Cleaned Medicines:**")
    unique_meds_sample = final_df['Medicines'].dropna().unique()[:15]
    for med in unique_meds_sample:
        st.write(f"- {med}")
    # === END OF ENHANCED CLEANING CODE ===

    st.session_state.final_df = final_df

    st.write("FINAL DATASET")
    st.write(final_df)


elif display == "KNOWLEDGE DISCOVERY IN DATA":


    if 'final_df' in st.session_state:
        final_df = st.session_state.final_df
    else:
        st.warning("Dataset not found. Please load or generate your dataset first.")
        st.stop()  # Prevent the rest from running


    def disease_prevalence_analysis(final_df):
        st.subheader(" Disease Prevalence Analysis")

        #Top 15 Most Common Diagnoses
        st.write("Top 15 Most Common Diagnoses")
        top_diseases = final_df['Diagnosis'].value_counts().head(15)

        fig1, ax1 = plt.subplots(figsize=(8, 5))
        top_diseases.plot(kind='barh', ax=ax1, color='skyblue')
        ax1.set_title("Top 15 Most Common Diagnoses")
        ax1.set_xlabel("Number of Cases")
        ax1.invert_yaxis()
        st.pyplot(fig1)

        #Top Diseases by Town
        st.write("Top Diseases by Town")
        town_disease = final_df.groupby(['Town', 'Diagnosis']).size().reset_index(name='count')
        top_town_diseases = town_disease.groupby('Town').apply(lambda x: x.nlargest(5, 'count')).reset_index(drop=True)

        fig2, ax2 = plt.subplots(figsize=(10, 6))
        for town in final_df['Town'].dropna().unique():
            town_data = top_town_diseases[top_town_diseases['Town'] == town].head(5)
            ax2.barh(town_data['Diagnosis'], town_data['count'], label=town, alpha=0.7)
        ax2.set_title("Top Diseases by Town")
        ax2.set_xlabel("Number of Cases")
        ax2.legend()
        st.pyplot(fig2)

        #Top Diseases by Gender
        st.write("Top Diseases by Gender")
        gender_disease = final_df.groupby(['Gender', 'Diagnosis']).size().reset_index(name='count')
        top_gender_diseases = gender_disease.groupby('Gender').apply(lambda x: x.nlargest(5, 'count')).reset_index(
            drop=True)

        fig3, ax3 = plt.subplots(figsize=(10, 6))
        for gender in final_df['Gender'].dropna().unique():
            gender_data = top_gender_diseases[top_gender_diseases['Gender'] == gender].head(5)
            ax3.bar(gender_data['Diagnosis'], gender_data['count'], label=gender, alpha=0.7)
        ax3.set_title("Top Diseases by Gender")
        ax3.set_ylabel("Number of Cases")
        ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45, ha='right')
        ax3.legend()
        st.pyplot(fig3)

        #Age Distribution for Common Diseases
        st.write("Age Distribution of Common Diseases")
        common_diseases = final_df['Diagnosis'].value_counts().head(6).index
        age_disease_data = final_df[final_df['Diagnosis'].isin(common_diseases)]

        fig4, ax4 = plt.subplots(figsize=(10, 6))
        sns.boxplot(data=age_disease_data, x='Diagnosis', y='Age', ax=ax4)
        ax4.set_title("Age Distribution of Common Diseases")
        ax4.set_xticklabels(ax4.get_xticklabels(), rotation=45, ha='right')
        ax4.set_ylabel("Age")
        st.pyplot(fig4)

        return top_diseases


    try:
        final_df
    except NameError:
        st.warning("Dataset not found. Please ensure your dataset variable is named `df` or `final_df`.")
    else:
        top_diseases = disease_prevalence_analysis(final_df)
        st.write("Top 15 Diseases Summary")
        st.dataframe(top_diseases)


    def medication_analysis(df):
        st.subheader("Medication Usage Patterns")

        # Extract medications
        def extract_medications(med_string):
            if pd.isna(med_string):
                return []

            # Normalize text
            text = str(med_string).lower().strip()

            # Replace '+' with ' + ' to make combos readable, but avoid splitting by '+'
            text = re.sub(r'\s*\+\s*', ' + ', text)

            # Split by semicolon, comma, or slash — common separators
            raw_meds = re.split(r'[;,/]', text)

            cleaned_meds = []
            for med in raw_meds:
                med = med.strip()
                if not med:
                    continue

                # Remove strange artifacts like '23', '65mg+23', etc.
                if re.match(r'^[\d\s\+\-\.]*(mg|ml|mcg|g|iu)?$', med):
                    continue

                # If starts with digits (e.g., '500mg amoxicillin') → move digits to end
                med = re.sub(r'^(\d+\s?(mg|ml|g|mcg|iu)\b)\s*', '', med)

                # Clean spacing
                med = re.sub(r'\s+', ' ', med).strip()

                # Capitalize properly
                med = med.title()

                # Remove isolated '+' or incomplete combos
                med = med.strip('+').strip()
                if not med:
                    continue

                cleaned_meds.append(med)

            # Merge dose fragments that appear after drug name
            merged = []
            for m in cleaned_meds:
                if re.match(r'^\d+\s?(mg|ml|g|mcg|iu)$', m.lower()) and merged:
                    merged[-1] = merged[-1] + " " + m
                else:
                    merged.append(m)

            return merged

        # Flatten all medications
        all_meds = []
        for meds in df['Medicines'].apply(extract_medications):
            all_meds.extend(meds)

        med_counter = Counter(all_meds)
        top_medications = pd.DataFrame(med_counter.most_common(20), columns=['Medication', 'Count'])

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        #Top medications
        axes[0, 0].barh(top_medications['Medication'].head(15), top_medications['Count'].head(15))
        axes[0, 0].set_title('Top 15 Most Prescribed Medications')
        axes[0, 0].invert_yaxis()

        #Top medications by diagnosis
        med_diagnosis_pairs = []
        for idx, row in df.iterrows():
            diagnosis = row['Diagnosis']
            medications = extract_medications(row['Medicines'])
            for med in medications:
                med_diagnosis_pairs.append((diagnosis, med))

        med_diagnosis_df = pd.DataFrame(med_diagnosis_pairs, columns=['Diagnosis', 'Medication'])
        top_diagnoses = df['Diagnosis'].value_counts().head(5).index

        for diagnosis in top_diagnoses:
            diagnosis_meds = med_diagnosis_df[med_diagnosis_df['Diagnosis'] == diagnosis][
                'Medication'].value_counts().head(5)
            axes[0, 1].bar(diagnosis_meds.index, diagnosis_meds.values, label=diagnosis, alpha=0.7)

        axes[0, 1].set_title('Top Medications by Diagnosis')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].legend()

        #Medications per prescription
        combo_counts = df['Medicines'].apply(lambda x: len(extract_medications(x))).value_counts().sort_index()
        combo_counts.plot(kind='bar', ax=axes[1, 0])
        axes[1, 0].set_title('Number of Medications per Prescription')
        axes[1, 0].set_xlabel('Number of Medications')

        #Medications by physician
        top_physicians = df['Physician/Clinician'].value_counts().head(5).index
        phys_med_data = []
        for physician in top_physicians:
            phys_meds = []
            for meds in df[df['Physician/Clinician'] == physician]['Medicines'].apply(extract_medications):
                phys_meds.extend(meds)
            top_med = Counter(phys_meds).most_common(1)[0] if phys_meds else ('None', 0)
            phys_med_data.append((physician, top_med[0], top_med[1]))
        phys_med_df = pd.DataFrame(phys_med_data, columns=['Physician', 'Top_Medication', 'Count'])
        axes[1, 1].bar(phys_med_df['Physician'], phys_med_df['Count'])
        axes[1, 1].set_title('Most Prescribed Medication by Top Physicians')
        axes[1, 1].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.write("Top 20 Most Prescribed Medications")
        st.dataframe(top_medications)

        return top_medications


    # Add a separator and then medication analysis
    st.markdown("---")
    st.write("Medication Insights Section")
    top_medications = medication_analysis(final_df)


    #COST ANALYSIS FUNCTION
    def cost_analysis(df):
        st.subheader("Cost Analysis")

        # Overall cost distribution
        st.write("Distribution of Total Spending")
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        ax1.hist(df['Total Spent'], bins=30, edgecolor='black', alpha=0.7)
        ax1.set_title('Distribution of Total Spending')
        ax1.set_xlabel('Total Spent')
        ax1.set_ylabel('Frequency')
        st.pyplot(fig1)

        # Average cost by diagnosis
        st.write("### Top 10 Most Expensive Diagnoses (Average Cost)")
        cost_by_diagnosis = df.groupby('Diagnosis')['Total Spent'].mean().sort_values(ascending=False).head(10)
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        cost_by_diagnosis.plot(kind='bar', ax=ax2, color='tomato')
        ax2.set_title('Top 10 Most Expensive Diagnoses (Average Cost)')
        ax2.set_ylabel('Average Cost')
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
        st.pyplot(fig2)

        # Average cost by town
        st.write("### Average Cost by Town")
        cost_by_town = df.groupby('Town')['Total Spent'].mean().sort_values(ascending=False)
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        cost_by_town.plot(kind='bar', ax=ax3, color='teal')
        ax3.set_title('Average Cost by Town')
        ax3.set_ylabel('Average Cost')
        ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45, ha='right')
        st.pyplot(fig3)

        # Cost vs number of medications
        st.write("### Cost vs Number of Medications (Up to 5)")
        df['Num_Medications'] = df['Medicines'].apply(
            lambda x: len(re.split(r'[;,]', str(x))) if pd.notna(x) else 0
        )

        # Filter to prescriptions with 1–5 meds only
        df_filtered = df[df['Num_Medications'].between(1, 5)]
        cost_vs_meds = df_filtered.groupby('Num_Medications')['Total Spent'].mean()

        fig4, ax4 = plt.subplots(figsize=(8, 5))
        ax4.plot(cost_vs_meds.index, cost_vs_meds.values, marker='o', linestyle='-')
        ax4.set_title('Cost vs Number of Medications')
        ax4.set_xlabel('Number of Medications')
        ax4.set_ylabel('Average Cost')
        st.pyplot(fig4)

        # Cost summary statistics
        st.write("Summary of Cost Statistics")
        stats = {
            'Mean Cost': f"Ghc{df['Total Spent'].mean():.2f}",
            'Median Cost': f"Ghc{df['Total Spent'].median():.2f}",
            'Max Cost': f"Ghc{df['Total Spent'].max():.2f}",
            'Min Cost': f"Ghc{df['Total Spent'].min():.2f}"
        }
        st.dataframe(pd.DataFrame(stats.items(), columns=["Metric", "Value"]))

        return cost_by_diagnosis

    # RUN COST ANALYSIS
    st.subheader("Hospital Cost Insights")
    cost_stats = cost_analysis(final_df)





elif display == "CLUSTERING":

    st.subheader("CLUSTERING PATIENTS USING K-MEANS")

    if 'final_df' in st.session_state:
        final_df = st.session_state.final_df
    else:
        st.error(
            "Dataset not found. Please navigate back to 'DATA PREPROCESSING' and run it first to create the dataset.")
        st.stop()

    features = ['Age', 'Total Spent', 'Gender', 'Diagnosis']

    # Define preprocessor to scale numerical and OHE categorical
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), ['Age', 'Total Spent']),
            ('cat', OneHotEncoder(handle_unknown='ignore'), ['Gender', 'Diagnosis'])
        ],
        remainder='drop'
    )

    X_processed = preprocessor.fit_transform(final_df[features])

    # Determine Optimal Number of Clusters (Elbow Method)
    k_optimal = 4
    kmeans = KMeans(n_clusters=k_optimal, random_state=42, n_init='auto')
    final_df['Cluster'] = kmeans.fit_predict(X_processed)

    st.write("CLUSTER SIZES:")
    st.dataframe(final_df['Cluster'].value_counts().reset_index())

    st.write("CLUSTER PROFILES (Mean Values):")
    # Examine the profile of each cluster
    cluster_profile = final_df.groupby('Cluster')[['Age', 'Total Spent']].mean()
    st.dataframe(cluster_profile)


    st.subheader("CLUSTERING HOSPITALS BASED ON TOTAL SPENT,MEDICINES PRESCRIBED AND AGE")


    hospital_df = (
            final_df.groupby('HOSPITAL').agg({
                'Total Spent': 'mean',
                'Age': 'mean',
                'Medicines': lambda x: x.mode().iloc[0] if not x.mode().empty else 'Unknown'
            })
            .reset_index()
        )

    st.subheader("Aggregated Hospital Data")
    st.dataframe(hospital_df.head())

    #Select K (Number of Clusters)
    k = st.selectbox("Select number of clusters (K)", options=[2, 3])

    features = ['Total Spent', 'Age', 'Medicines']
    preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), ['Total Spent', 'Age']),
                ('cat', OneHotEncoder(handle_unknown='ignore'), ['Medicines'])
            ],
            remainder='drop'
        )

    X_processed = preprocessor.fit_transform(hospital_df[features])

    #  K-Means Clustering
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    hospital_df['Cluster'] = kmeans.fit_predict(X_processed)

    # Show Clustered Data
    st.subheader("Clustered Hospitals")
    cluster_summary = (
            hospital_df.groupby('Cluster')['HOSPITAL']
            .apply(list)
            .reset_index()
            .rename(columns={'HOSPITAL': 'Hospitals in Cluster'})
        )
    st.dataframe(cluster_summary)

    # Cluster Profiles
    st.subheader("Cluster Profiles (Mean Values)")
    profile = hospital_df.groupby('Cluster')[['Total Spent', 'Age']].mean().reset_index()
    st.dataframe(profile)


elif display == "MARKET BASKET ANALYSIS":

    st.subheader("MARKET BASKET ANALYSIS: Diagnosis & Medicines")
    st.write("Goal: Discover which diagnoses are frequently associated with specific prescribed medicines.")

    if "final_df" not in st.session_state:
        st.error("Please run the 'DATA PREPROCESSING' step first to load the final data.")
    else:
        arm_df = st.session_state.final_df.copy()

        # Ensure 'Diagnosis' and 'Medicines' columns exist and clean data
        required_cols = ['Diagnosis', 'Medicines']
        if not all(col in arm_df.columns for col in required_cols):
            st.error(f"Missing required columns: {', '.join(required_cols)}")
        else:
            # Data cleaning and preparation
            st.write("Data Preparation:")

            # Check for NaN values
            nan_count_med = arm_df['Medicines'].isna().sum()
            nan_count_diag = arm_df['Diagnosis'].isna().sum()

            if nan_count_med > 0:
                st.warning(f"Found {nan_count_med} NaN values in Medicines column. They will be removed.")
                arm_df = arm_df.dropna(subset=['Medicines'])

            if nan_count_diag > 0:
                st.warning(f"Found {nan_count_diag} NaN values in Diagnosis column. They will be removed.")
                arm_df = arm_df.dropna(subset=['Diagnosis'])

            # Convert to string and clean
            arm_df['Medicines'] = arm_df['Medicines'].astype(str)
            arm_df['Diagnosis'] = arm_df['Diagnosis'].astype(str)

            # Remove any empty strings or "nan" values
            arm_df = arm_df[arm_df['Medicines'] != 'nan']
            arm_df = arm_df[arm_df['Medicines'].str.strip() != '']
            arm_df = arm_df[arm_df['Diagnosis'] != 'nan']
            arm_df = arm_df[arm_df['Diagnosis'].str.strip() != '']

            st.write(f"Working with {len(arm_df)} transactions after cleaning")

            # Show diagnosis distribution
            st.subheader("Diagnosis Distribution")
            diagnosis_counts = arm_df['Diagnosis'].value_counts()

            col1, col2 = st.columns(2)
            with col1:
                st.write("**Top 10 Diagnoses:**")
                st.dataframe(diagnosis_counts.head(10))
            with col2:
                # Count antenatal vs other diagnoses
                antenatal_count = len([d for d in diagnosis_counts.index if 'antenatal' in str(d).lower()])
                other_count = len(diagnosis_counts) - antenatal_count
                st.write("**Diagnosis Types:**")
                st.write(f"Antenatal-related: {antenatal_count}")
                st.write(f"Other diagnoses: {other_count}")
                st.write(f"Total unique diagnoses: {len(diagnosis_counts)}")

            # Show data overview
            col1, col2 = st.columns(2)
            with col1:
                st.write("Unique Diagnoses:", len(arm_df['Diagnosis'].unique()))
                # Show sample of non-antenatal diagnoses
                non_antenatal_diagnoses = [d for d in arm_df['Diagnosis'].unique() if 'antenatal' not in str(d).lower()]
                st.write("Sample Non-Antenatal Diagnoses:", non_antenatal_diagnoses[:10])
            with col2:
                # Count unique medicines (after splitting)
                all_meds = []
                for med_string in arm_df['Medicines']:
                    medicines = [med.strip() for med in str(med_string).replace(',', ';').split(';') if med.strip()]
                    all_meds.extend(medicines)
                st.write("Unique Medicines:", len(set(all_meds)))
                st.write("Sample Medicines:", list(set(all_meds))[:8])


            # Create transactions with prefixes for clear separation
            def create_transaction(row):
                diagnosis = f"DIAGNOSIS:{str(row['Diagnosis']).strip()}"
                medicines = [f"MEDICINE:{med.strip()}" for med in str(row['Medicines']).replace(',', ';').split(';') if
                             med.strip()]
                return [diagnosis] + medicines


            transactions_list = arm_df.apply(create_transaction, axis=1).tolist()

            # Display sample transactions
            with st.expander("View Sample Transactions (with prefixes)"):
                for i, transaction in enumerate(transactions_list[:5]):
                    st.write(f"Transaction {i + 1}: {transaction}")

            # One-hot encode transactions
            try:
                te = TransactionEncoder()
                te_array = te.fit(transactions_list).transform(transactions_list)
                basket = pd.DataFrame(te_array, columns=te.columns_)

                st.success(f"Successfully encoded {len(basket)} transactions with {len(basket.columns)} unique items")

            except Exception as e:
                st.error(f"Error in transaction encoding: {e}")
                # Use fallback encoding method
                st.info("Trying alternative encoding method...")

                # Fallback: use crosstab method
                transaction_data = []
                for idx, items in enumerate(transactions_list):
                    for item in items:
                        transaction_data.append({'transaction_id': idx, 'item': item})

                transaction_df = pd.DataFrame(transaction_data)
                basket = pd.crosstab(transaction_df['transaction_id'], transaction_df['item']).astype(bool)
                st.write(f"Alternative encoding - Basket shape: {basket.shape}")

            # Parameter settings - MORE AGGRESSIVE FOR MORE RULES
            st.subheader("Algorithm Parameters")
            col1, col2, col3 = st.columns(3)
            with col1:
                min_support = st.slider("Minimum Support", 0.005, 0.1, 0.01, 0.001,
                                        help="Minimum frequency of itemsets in the data (0.01 = 1%)")
            with col2:
                min_confidence = st.slider("Minimum Confidence", 0.3, 1.0, 0.5, 0.05,
                                           help="Minimum confidence for association rules (0.5 = 50%)")
            with col3:
                min_lift = st.slider("Minimum Lift", 1.0, 5.0, 1.0, 0.1,
                                     help="Minimum lift for meaningful associations (lift > 1 = positive association)")

            # Hardcode max antenatal rules to 2
            max_antenatal_rules = 2
            total_rules_needed = 10

            # Apriori algorithm with MORE AGGRESSIVE parameters
            try:
                with st.spinner("Finding frequent itemsets..."):
                    frequent_itemsets = apriori(basket,
                                                min_support=min_support,
                                                use_colnames=True,
                                                max_len=3)  # Reduced to 3 for more combinations

                if frequent_itemsets.empty:
                    st.warning("No frequent itemsets found. Try lowering the support threshold.")
                    st.info(f"Current support threshold: {min_support}. Try 0.005-0.01 for more results.")
                else:
                    st.success(f"Found {len(frequent_itemsets)} frequent itemsets")

                    # Display top frequent itemsets
                    with st.expander("View Top Frequent Itemsets"):
                        frequent_itemsets_display = frequent_itemsets.copy()
                        frequent_itemsets_display['itemset'] = frequent_itemsets_display['itemsets'].apply(
                            lambda x: ', '.join(
                                [item.replace('DIAGNOSIS:', 'D:').replace('MEDICINE:', 'M:') for item in list(x)])
                        )
                        frequent_itemsets_display = frequent_itemsets_display[['itemset', 'support']].sort_values(
                            'support', ascending=False)
                        st.dataframe(frequent_itemsets_display.head(15))

                    # Generate association rules with adjusted confidence
                    with st.spinner("Generating association rules..."):
                        try:
                            rules = association_rules(frequent_itemsets,
                                                      metric="confidence",
                                                      min_threshold=min_confidence)
                        except TypeError as e:
                            if "num_itemsets" in str(e):
                                rules = association_rules(frequent_itemsets,
                                                          metric="confidence",
                                                          min_threshold=min_confidence,
                                                          num_itemsets=len(frequent_itemsets))
                            else:
                                raise e

                    if rules.empty:
                        st.warning("No association rules found. Try reducing the confidence threshold.")
                        st.info("Try setting confidence to 0.3-0.4 and support to 0.005-0.01")
                    else:
                        st.success(f"Generated {len(rules)} association rules")

                        # Prepare readable columns (remove prefixes for display)
                        rules = rules.copy()
                        rules['antecedents_str'] = rules['antecedents'].apply(
                            lambda x: ', '.join(
                                [item.replace('DIAGNOSIS:', '').replace('MEDICINE:', '') for item in list(x)])
                        )
                        rules['consequents_str'] = rules['consequents'].apply(
                            lambda x: ', '.join(
                                [item.replace('DIAGNOSIS:', '').replace('MEDICINE:', '') for item in list(x)])
                        )

                        # CRITICAL: Filter for diagnosis → medicine rules only
                        diagnosis_medicine_rules = rules[
                            # Antecedents must contain ONLY diagnoses (no medicines)
                            rules['antecedents'].apply(
                                lambda x: any(item.startswith('DIAGNOSIS:') for item in x) and
                                          all(not item.startswith('MEDICINE:') for item in x)
                            ) &
                            # Consequents must contain ONLY medicines (no diagnoses)
                            rules['consequents'].apply(
                                lambda x: any(item.startswith('MEDICINE:') for item in x) and
                                          all(not item.startswith('DIAGNOSIS:') for item in x)
                            ) &
                            (rules['lift'] >= min_lift)
                            ].sort_values(['confidence', 'lift'], ascending=False)

                        if diagnosis_medicine_rules.empty:
                            st.warning(f"No diagnosis→medicine rules found with lift >= {min_lift}")
                            st.info("Try setting lift to 1.0 and confidence to 0.3")

                            # Show all rules for debugging
                            with st.expander("View All Rules (for debugging)"):
                                all_rules_display = rules[[
                                    'antecedents_str', 'consequents_str', 'support', 'confidence', 'lift'
                                ]].rename(columns={
                                    'antecedents_str': 'IF',
                                    'consequents_str': 'THEN',
                                    'support': 'Support',
                                    'confidence': 'Confidence',
                                    'lift': 'Lift'
                                }).head(20)
                                st.dataframe(all_rules_display)

                        else:
                            st.success(f"Found {len(diagnosis_medicine_rules)} diagnosis→medicine rules")

                            # SEPARATE ANTENATAL AND NON-ANTENATAL RULES
                            antenatal_rules = diagnosis_medicine_rules[
                                diagnosis_medicine_rules['antecedents_str'].str.contains('antenatal', case=False,
                                                                                         na=False)
                            ].head(max_antenatal_rules)

                            non_antenatal_rules = diagnosis_medicine_rules[
                                ~diagnosis_medicine_rules['antecedents_str'].str.contains('antenatal', case=False,
                                                                                          na=False)
                            ]

                            # Calculate how many non-antenatal rules we need
                            non_antenatal_needed = total_rules_needed - len(antenatal_rules)

                            # If we don't have enough non-antenatal rules, take what we have
                            if len(non_antenatal_rules) < non_antenatal_needed:
                                non_antenatal_selected = non_antenatal_rules
                                st.warning(
                                    f"Only found {len(non_antenatal_rules)} non-antenatal rules. Showing all available.")
                            else:
                                non_antenatal_selected = non_antenatal_rules.head(non_antenatal_needed)

                            # Combine to get final rules
                            final_rules = pd.concat([antenatal_rules, non_antenatal_selected], ignore_index=True)
                            final_rules = final_rules.sort_values(['confidence', 'lift'], ascending=False)

                            # Display final balanced diagnosis→medicine rules
                            st.subheader(f"Diagnosis → Medicine Association Rules ({len(final_rules)} Total Rules)")

                            final_rules_display = final_rules[[
                                'antecedents_str', 'consequents_str', 'support', 'confidence', 'lift'
                            ]].rename(columns={
                                'antecedents_str': 'Diagnosis',
                                'consequents_str': 'Recommended Medicine',
                                'support': 'Support',
                                'confidence': 'Confidence',
                                'lift': 'Lift'
                            }).reset_index(drop=True)

                            # Add row numbers starting from 1
                            final_rules_display.index = final_rules_display.index + 1
                            st.dataframe(final_rules_display)

                            # Summary statistics
                            st.subheader("Association Rules Summary")

                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Total Rules Displayed", len(final_rules))
                                st.metric("Antenatal Rules", len(antenatal_rules))
                            with col2:
                                st.metric("Other Diagnosis Rules", len(non_antenatal_selected))
                                st.metric("Avg Confidence", f"{final_rules['confidence'].mean():.3f}")
                            with col3:
                                st.metric("Avg Support", f"{final_rules['support'].mean():.3f}")
                                st.metric("Avg Lift", f"{final_rules['lift'].mean():.3f}")

                            # Show diagnosis variety
                            st.subheader("Diagnosis Variety in Rules")
                            unique_diagnoses_in_rules = final_rules_display['Diagnosis'].value_counts()
                            st.write(f"**Unique diagnoses in displayed rules:** {len(unique_diagnoses_in_rules)}")
                            st.dataframe(unique_diagnoses_in_rules)

                            # Show original full rules in expander for reference
                            with st.expander("View All Original Diagnosis→Medicine Rules"):
                                st.write(f"Total original diagnosis→medicine rules: {len(diagnosis_medicine_rules)}")
                                full_rules_display = diagnosis_medicine_rules[[
                                    'antecedents_str', 'consequents_str', 'support', 'confidence', 'lift'
                                ]].rename(columns={
                                    'antecedents_str': 'Diagnosis',
                                    'consequents_str': 'Recommended Medicine',
                                    'support': 'Support',
                                    'confidence': 'Confidence',
                                    'lift': 'Lift'
                                }).head(50)
                                st.dataframe(full_rules_display)

                            # Adjustment suggestions if we don't have enough rules
                            if len(final_rules) < total_rules_needed:
                                st.warning(f"Only found {len(final_rules)} rules. Try these adjustments to get more:")
                                st.info("""
                                **To get more rules:**
                                1. Lower Support to 0.005-0.008
                                2. Lower Confidence to 0.3-0.4  
                                3. Keep Lift at 1.0
                                4. Ensure medicines are properly cleaned and separated
                                """)

            except Exception as e:
                st.error(f"Error in association rules mining: {str(e)}")
                st.info("""
                **Common Solutions:**
                - **Support too high**: Lower to 0.005-0.01
                - **Confidence too high**: Lower to 0.3-0.5
                - **Data issues**: Check if medicines are properly separated by semicolons
                - **Memory issues**: Reduce max_len parameter in apriori to 3
                """)















